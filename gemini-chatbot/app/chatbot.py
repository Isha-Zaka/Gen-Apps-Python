from app.gemini_client import GeminiClient


class Chatbot:
    def __init__(self):
        self.gemini = GeminiClient()
    
    def send_message(self, message:str):
        response = self.gemini.generate_response(message)
        
        return response