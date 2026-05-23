"""Response generation for the assignment chatbot."""

from __future__ import annotations

from typing import Dict, List


def _ensure_sentence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.endswith((".", "!", "?")):
        return cleaned
    return f"{cleaned}."


def _sense_summary(wsd_results: List[Dict]) -> List[str]:
    summaries = []
    for result in wsd_results:
        summaries.append(
            f'I interpreted "{result["word"]}" as "{result["selected_sense"]}" meaning {result["definition"]}.'
        )
    return summaries


def _clarification_question(result: Dict) -> str:
    options = result.get("top_options", [])[:2]
    if len(options) >= 2:
        first = options[0]["label"]
        second = options[1]["label"]
        return (
            f'The word "{result["word"]}" is ambiguous here. '
            f'Do you mean "{first}" or "{second}"?'
        )
    return f'I need a little clarification for the word "{result["word"]}". What sense do you mean?'


def generate_clarification_ack(word: str, chosen_option: Dict) -> str:
    return (
        f'Understood. I will use "{chosen_option["label"]}" for the word "{word}". '
        f'That means {chosen_option["definition"]}. Please continue.'
    )


def generate_response(
    user_text: str,
    wsd_results: List[Dict],
    coref_result: Dict,
    memory,
) -> str:
    """Generate a simple, explainable, context-aware response."""

    for result in wsd_results:
        if result["needs_clarification"]:
            return _clarification_question(result)

    response_parts: List[str] = []
    mappings = coref_result.get("mappings", [])
    if mappings:
        mapping_text = ", ".join(
            [f'{item["pronoun"]} -> {item["resolved_to"]}' for item in mappings]
        )
        response_parts.append(f"I resolved the references as: {mapping_text}.")

    if wsd_results:
        response_parts.extend(_sense_summary(wsd_results))

    resolved_text = coref_result.get("resolved_text", user_text)
    if resolved_text and resolved_text != user_text:
        response_parts.append(f"So I understand the message as: {_ensure_sentence(resolved_text)}")

    if wsd_results:
        key_word = wsd_results[0]["word"]
        key_sense = wsd_results[0]["selected_sense"].lower()
        if key_word == "bank" and "financial" in key_sense:
            response_parts.append("It sounds like you are talking about a financial place. What happened there?")
        elif key_word == "bank" and "river" in key_sense:
            response_parts.append("That suggests a place near water. What was happening at the river side?")
        elif key_word == "bat" and "animal" in key_sense:
            response_parts.append("That sounds like the animal sense of bat. Was it flying or resting somewhere?")
        elif key_word == "bat" and "sports" in key_sense:
            response_parts.append("That sounds like sports equipment. Were you playing or watching a match?")
        elif key_word == "charge" and "electrical" in key_sense:
            response_parts.append("I understand this as power or battery related. Was the device charging properly?")
        elif key_word == "light" and "illumination" in key_sense:
            response_parts.append("So here light refers to brightness. Was the room bright enough?")
        else:
            response_parts.append("I used the available context and memory to interpret your message.")
    else:
        recent_entities = memory.get_recent_entities(limit=3)
        if recent_entities:
            response_parts.append(
                f'I am tracking the recent context around: {", ".join(entity["text"] for entity in recent_entities)}.'
            )
        response_parts.append("Please continue with the next part of the conversation.")

    return " ".join(response_parts)
