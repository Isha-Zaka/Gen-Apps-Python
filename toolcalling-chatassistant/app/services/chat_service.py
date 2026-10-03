from app.config import (
    MAX_HISTORY_MESSAGES,
    SYSTEM_INSTRUCTION,
)
from app.providers.manager import ProviderManager


class ChatService:

    def __init__(self, provider: ProviderManager):
        self.provider = provider
        self.history = []

    def send_message(self, message: str) -> str:
        self.history.append(
            {
                "role": "user",
                "content": message,
            }
        )

        recent_history = self._get_recent_history()

        response = self.provider.generate(
            messages=recent_history,
            system_instruction=SYSTEM_INSTRUCTION,
        )

        self.history.append(
            {
                "role": "assistant",
                "content": response,
            }
        )

        return response

    def _get_recent_history(self) -> list[dict]:
        return self.history[-MAX_HISTORY_MESSAGES:]

    def clear_history(self) -> None:
        self.history.clear()