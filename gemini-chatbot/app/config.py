import os

from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY=os.getenv("GEMINI_API_KEY")
MODEL_NAME="gemini-3.8-flash"

SYSTEM_INSTRUCTION=(
    "You are a helpful programming assistant. "
    "Give clear and concise answers with simple examples."
)

MAX_HISTORY_MESSAGES=10

if not GEMINI_API_KEY:
    raise ValueError("Gemini API Key is not configured")