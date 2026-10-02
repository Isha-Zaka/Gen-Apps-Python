from google import genai
from google.genai.errors import ClientError, ServerError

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

            return response.text, None
        
        except ClientError as error:
            if error.code == 429:
                return None, "rate_limit"

            return None, "client_error"

        except ServerError as error:
            if error.code == 503:
                return None, "service_unavailable"
            
            return None, "server_error"
