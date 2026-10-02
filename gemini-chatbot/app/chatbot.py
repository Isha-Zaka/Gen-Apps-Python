from app.gemini_client import GeminiClient


class Chatbot:
    def __init__(self):
        self.gemini = GeminiClient()
        self.history = []

    def send_message(self, message: str) -> str:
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
        messages = []

        for message in self.history:
            role = message["role"]
            content = message["content"]

            messages.append(f"{role}: {content}")

        return "\n".join(messages)