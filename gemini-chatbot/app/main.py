from app.chatbot import Chatbot


def main():
    chatbot = Chatbot()
    
    print("Chatbot started")
    print("Type 'exit' to quit\n")
    
    while True:
        user_message = input("You: ").strip()
        
        if not user_message:
            print("Bot: Please enter a message.\n")
            continue
        
        if user_message.lower() == "exit":
            print("Bot: Goodbye!")
            break
        
        response = chatbot.send_message(user_message)
        
        print(f"Bot: {response}\n")


if __name__ == "__main__":
    main()