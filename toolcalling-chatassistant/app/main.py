from app.providers.gemini import GeminiProvider
from app.providers.groq import GroqProvider
from app.providers.manager import ProviderManager
from app.services.chat_service import ChatService


def main():
    provider_manager = ProviderManager(
        primary=GeminiProvider(),
        fallback=GroqProvider(),
    )

    chat_service = ChatService(
        provider=provider_manager
    )

    print("Tool Calling Chat Assistant")
    print("Type 'exit' to quit.")
    print("Type 'clear' to clear the conversation.\n")

    while True:
        user_message = input("You: ").strip()

        if not user_message:
            continue

        if user_message.lower() == "exit":
            print("Assistant: Goodbye!")
            break

        if user_message.lower() == "clear":
            chat_service.clear_history()
            print("Assistant: Conversation cleared.\n")
            continue

        try:
            response = chat_service.send_message(
                user_message
            )

            print(f"Assistant: {response}\n")

        except Exception as error:
            print(
                f"Assistant: Something went wrong: {error}\n"
            )


if __name__ == "__main__":
    main()