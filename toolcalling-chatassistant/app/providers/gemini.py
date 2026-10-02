from google import genai
from google.genai import types

from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.providers.base import LLMProvider


class GeminiProvider(LLMProvider):

    def __init__(self):
        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

    def generate(
        self,
        messages: list[dict],
        system_instruction: str | None = None,
    ) -> str:

        gemini_contents = self._convert_messages(messages)

        response = self.client.models.generate_content(
            model=GEMINI_MODEL,
            contents=gemini_contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction
            ),
        )

        return response.text

    def _convert_messages(
        self,
        messages: list[dict],
    ) -> list[types.Content]:

        contents = []

        for message in messages:
            role = message["role"]
            content = message["content"]

            gemini_role = (
                "model"
                if role == "assistant"
                else "user"
            )

            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[
                        types.Part.from_text(
                            text=content
                        )
                    ],
                )
            )

        return contents