import os

from dotenv import load_dotenv


load_dotenv()

SYSTEM_INSTRUCTION = (
    "You are a helpful assistant. "
    "Give clear and concise responses."
)

MAX_HISTORY_MESSAGES = 10

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3.8-flash"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "openai/gpt-oss-120b"

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY API is not configured properly")

if not GEMINI_API_KEY:
    raise ValueError("GROK_API_KEY is not configured properly")