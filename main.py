"""Command line entry point for the context-aware NLP bot."""

from __future__ import annotations

from src.chatbot import ContextAwareChatbot
from src.utils import ensure_nltk_resources


def main() -> None:
    ensure_nltk_resources()
    bot = ContextAwareChatbot()

    print("Context-Aware Conversational NLP Bot")
    print("Type your message. Type 'exit' to quit.\n")

    while True:
        user_text = input("You: ").strip()
        if user_text.lower() == "exit":
            print("Bot: Goodbye.")
            break
        if not user_text:
            print("Bot: Please enter a sentence so I can analyse it.")
            continue

        result = bot.process_input(user_text)
        print(result["display"])


if __name__ == "__main__":
    main()
