
# Gemini Python Chatbot

A basic command-line chatbot built with Python and the Gemini API.

This GenAI chatbot works without using higher-level frameworks such as LangChain.

## Features

- Gemini API integration
- Command-line chat interface
- System instructions
- In-memory conversation history
- Limited conversation context
- Basic API error handling
- Environment variable configuration
- Clean project structure

## Architecture

```text
User
 ↓
main.py
 ↓
Chatbot
 ├── system instructions
 ├── conversation history
 └── context handling
 ↓
GeminiClient
 ↓
Gemini API
```
