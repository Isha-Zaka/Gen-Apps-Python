from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.manager import ProviderManager


def main():
    provider = ProviderManager(
        primary=GeminiProvider(),
        fallback=GroqProvider(),
    )

    messages = [
        {
            "role": "user",
            "content": "My name is Isha.",
        },
        {
            "role": "assistant",
            "content": "Nice to meet you, Isha.",
        },
        {
            "role": "user",
            "content": "What is my name?",
        },
    ]

    response = provider.generate(
        messages=messages,
        system_instruction="You are a helpful assistant.",
    )

    print(response)


if __name__ == "__main__":
    main()