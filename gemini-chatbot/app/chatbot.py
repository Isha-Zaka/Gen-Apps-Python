from app.gemini_client import GeminiClient
from app.config import MAX_HISTORY_MESSAGES, SYSTEM_INSTRUCTION


class Chatbot:
    def __init__(self):
        self.gemini = GeminiClient()
        self.history = []
        self.system_instructions=SYSTEM_INSTRUCTION

    def send_message(self, message: str):
        # Add current user message
        self.history.append(
            {
                "role": "user",
                "content": message,
            }
        )

        # Build conversation prompt
        prompt = self._build_prompt()

        response, error = self.gemini.generate_response(prompt)

        # API failed
        if error:
            # Remove the user message because this conversation turn failed
            self.history.pop()
            
            if error == "rate_limit":
                return "Gemini free-tier limit has been reached. Please try again later."
            
            if error == "service_unavailable":
                return "Gemini is temporarily overloaded. Please try again shortly."

            return "Gemini is currently busy. Please try again in a moment."

        # Only store successful Gemini responses
        self.history.append(
            {
                "role": "assistant",
                "content": response,
            }
        )

        return response

    def _build_prompt(self) -> str:
        messages = [
            f"system: {self.system_instructions}"
        ]
        
        recent_history = self.history[-MAX_HISTORY_MESSAGES:]


        for message in recent_history:
            role = message["role"]
            content = message["content"]

            messages.append(f"{role}: {content}")

        return "\n".join(messages)