"""Demo test cases for the assignment project."""

from __future__ import annotations

from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.chatbot import ContextAwareChatbot
from src.utils import ensure_nltk_resources


def print_result(title: str, result: dict) -> None:
    print(f"\n{'=' * 70}")
    print(title)
    print(f"{'=' * 70}")
    print(f"Original input: {result['normalized_text']}")
    print(f"Detected ambiguous words: {[item['word'] for item in result['wsd_results']]}")
    print("Selected senses:")
    if result["wsd_results"]:
        for sense in result["wsd_results"]:
            print(f"  - {sense['word']}: {sense['selected_sense']} ({sense['definition']})")
    else:
        print("  - None")
    print(f"Resolved references: {result['coref_result']['resolved_text']}")
    print(f"Final bot response: {result['response']}")


def run_demo_cases() -> None:
    ensure_nltk_resources()
    cases = [
        "He went to the bank to deposit money.",
        "Riya met Sanya. She gave her a book.",
        "Rahul went to the bank. He sat near it.",
        "The bat flew out of the cave at night.",
        "Please charge the phone before the meeting.",
    ]

    for index, case in enumerate(cases, start=1):
        bot = ContextAwareChatbot()
        result = bot.process_input(case)
        print_result(f"Test Case {index}", result)

    print(f"\n{'=' * 70}")
    print("Multi-turn Demo")
    print(f"{'=' * 70}")
    bot = ContextAwareChatbot()
    conversation = [
        "I went to the bank yesterday.",
        "financial bank",
        "I deposited money there.",
    ]
    for turn in conversation:
        result = bot.process_input(turn)
        print(f"User: {turn}")
        print(f"Bot: {result['response']}")


if __name__ == "__main__":
    run_demo_cases()
