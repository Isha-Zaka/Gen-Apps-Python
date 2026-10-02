from app.providers.gemini import GeminiProvider


def main():
    provider = GeminiProvider()
    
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
    
    response = provider.generate(messages,system_instruction=(
            "You are a helpful programming assistant."
        ),)
    
    print(response)



if __name__ == "__main__":
    main()
