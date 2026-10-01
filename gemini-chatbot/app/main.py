from app.chatbot import Chatbot


def main():
    chatbot = Chatbot()
    
    print("Chatbot started")
    print("Type 'exit' to quit\n")
    
    while True:
        user_message = input("You: ")
        
        if user_message.strip().lower() == "exit":
            print("Bot: Goodbye!")
            break
        
        response = chatbot.send_message(user_message)
        
        print(f"Bot: {response}\n")


if __name__ == "__main__":
    main()