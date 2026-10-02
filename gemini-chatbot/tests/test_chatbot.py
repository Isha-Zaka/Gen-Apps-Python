from unittest.mock import Mock

from app.chatbot import Chatbot


def test_send_message_returns_response():
    chatbot = Chatbot()

    chatbot.gemini = Mock()
    chatbot.gemini.generate_response.return_value = (
        "Python is a programming language.",
        None,
    )

    response = chatbot.send_message("What is Python?")

    assert response == "Python is a programming language."


def test_successful_message_is_added_to_history():
    chatbot = Chatbot()

    chatbot.gemini = Mock()
    chatbot.gemini.generate_response.return_value = (
        "Hello!",
        None,
    )

    chatbot.send_message("Hi")

    assert len(chatbot.history) == 2

    assert chatbot.history[0] == {
        "role": "user",
        "content": "Hi",
    }

    assert chatbot.history[1] == {
        "role": "assistant",
        "content": "Hello!",
    }


def test_failed_request_is_not_saved_in_history():
    chatbot = Chatbot()

    chatbot.gemini = Mock()
    chatbot.gemini.generate_response.return_value = (
        None,
        "service_unavailable",
    )

    response = chatbot.send_message("Tell me about Python")

    assert len(chatbot.history) == 0
    assert "overloaded" in response.lower()


def test_rate_limit_error():
    chatbot = Chatbot()

    chatbot.gemini = Mock()
    chatbot.gemini.generate_response.return_value = (
        None,
        "rate_limit",
    )

    response = chatbot.send_message("Explain Java")

    assert "limit" in response.lower()


def test_conversation_history_is_sent_to_model():
    chatbot = Chatbot()

    chatbot.gemini = Mock()

    chatbot.gemini.generate_response.side_effect = [
        ("Nice to meet you.", None),
        ("Your name is Isha.", None),
    ]

    chatbot.send_message("My name is Isha")
    chatbot.send_message("What is my name?")

    second_prompt = (
        chatbot.gemini
        .generate_response
        .call_args_list[1]
        .args[0]
    )

    assert "My name is Isha" in second_prompt
    assert "What is my name?" in second_prompt