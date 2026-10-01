from google import genai
from google.genai.errors import ServerError

from app.config import GEMINI_API_KEY, MODEL_NAME


class GeminiClient:
    def __init__(self):
        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

    def generate_response(self, prompt: str) -> str:
        try:
            response = self.client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt,
            )

            return response.text

        except ServerError as error:
            return None
