from groq import Groq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.providers.base import LLMProvider


class GroqProvider(LLMProvider):

    def __init__(self):
        self.client = Groq(
            api_key=GROQ_API_KEY
        )

    def generate(
        self,
        messages: list[dict],
        system_instruction: str | None = None,
    ) -> str:

        groq_messages = self._convert_messages(
            messages,
            system_instruction,
        )

        response = self.client.chat.completions.create(
            model=GROQ_MODEL,
            messages=groq_messages,
        )

        return response.choices[0].message.content

    def _convert_messages(
        self,
        messages: list[dict],
        system_instruction: str | None,
    ) -> list[dict]:

        groq_messages = []

        if system_instruction:
            groq_messages.append(
                {
                    "role": "system",
                    "content": system_instruction,
                }
            )

        groq_messages.extend(messages)

        return groq_messages