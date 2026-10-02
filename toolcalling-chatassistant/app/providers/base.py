from abc import ABC, abstractmethod


class LLMProvider(ABC):
    
    @abstractmethod
    def generate(
        self, messages:list[dict], 
        system_instruction: str | None = None
        ) -> str:
        pass