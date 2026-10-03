from app.providers.base import LLMProvider


class ProviderManager:
    def __init__(
        self,
        primary: LLMProvider,
        fallback: LLMProvider,
    ):
        self.primary = primary
        self.fallback = fallback

    def generate(
        self,
        messages: list[dict],
        system_instruction: str | None = None,
    ) -> str:

        try:
            return self.primary.generate(
                messages=messages,
                system_instruction=system_instruction,
            )

        except Exception:
            return self.fallback.generate(
                messages=messages,
                system_instruction=system_instruction,
            )