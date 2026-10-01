from app.gemini_client import GeminiClient


class Chatbot:
    def __init__(self):
        self.gemini = GeminiClient()
        self.history = []
    
    def send_message(self, message:str):
        self.history.append({"role":"user","content":message})
        
        prompt = self._build_prompt()
        
        
        response = self.gemini.generate_response(prompt)
        
        self.history.append({"role":"assistant","content":response})
        
        return response
    
    def _build_prompt(self)-> str:
        prompt = ""
        
        for message in self.history:
            role = message["role"]
            content = message["content"]
            
            prompt += "f{role}:{content}\n"

        return prompt 
            