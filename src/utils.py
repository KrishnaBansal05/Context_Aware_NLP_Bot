"""Utility helpers shared across modules."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Set

import nltk


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "ambiguous_words.json"

STOPWORD_FALLBACK = {
    "a",
    "an",
    "the",
    "is",
    "am",
    "are",
    "was",
    "were",
    "to",
    "of",
    "and",
    "in",
    "on",
    "for",
    "with",
    "at",
    "by",
    "it",
    "he",
    "she",
    "they",
    "this",
    "that",
    "there",
}

PERSON_PRONOUNS = {"he", "she", "him", "her", "his", "hers"}
NON_PERSON_PRONOUNS = {"it", "its"}
PLURAL_PRONOUNS = {"they", "them", "their", "theirs"}
LOCATION_PRONOUNS = {"there"}
DEMONSTRATIVE_PRONOUNS = {"this", "that", "these", "those"}

COMMON_SENTENCE_STARTERS = {
    "The",
    "A",
    "An",
    "This",
    "That",
    "These",
    "Those",
    "He",
    "She",
    "It",
    "They",
    "We",
    "I",
    "Please",
}

NAME_GENDER_HINTS = {
    "riya": "female",
    "sanya": "female",
    "rahul": "male",
    "arjun": "male",
    "meera": "female",
    "anita": "female",
}

LOCATION_WORDS = {
    "bank",
    "park",
    "school",
    "office",
    "market",
    "library",
    "river",
    "station",
    "room",
    "city",
    "village",
    "hospital",
}

OBJECT_WORDS = {
    "book",
    "phone",
    "bag",
    "lamp",
    "bat",
    "charge",
    "light",
}


def ensure_nltk_resources() -> None:
    """Check local NLTK resources without forcing noisy network downloads."""
    resource_map = [
        "tokenizers/punkt",
        "corpora/wordnet",
        "corpora/omw-1.4",
        "corpora/stopwords",
        "taggers/averaged_perceptron_tagger",
        "taggers/averaged_perceptron_tagger_eng",
    ]

    for lookup_path in resource_map:
        try:
            nltk.data.find(lookup_path)
        except LookupError:
            continue


def load_ambiguous_words() -> Dict:
    with DATA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_stopwords() -> Set[str]:
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except LookupError:
        return set(STOPWORD_FALLBACK)


def simple_sentence_split(text: str) -> List[str]:
    try:
        return nltk.sent_tokenize(text)
    except LookupError:
        chunks = re.split(r"(?<=[.!?])\s+", text.strip())
        return [chunk for chunk in chunks if chunk]


def normalize_for_overlap(tokens: Iterable[str]) -> List[str]:
    stop_words = get_stopwords()
    cleaned = []
    for token in tokens:
        token_lower = token.lower()
        if token_lower.isalpha() and token_lower not in stop_words:
            cleaned.append(token_lower)
    return cleaned


def guess_gender(name: str):
    return NAME_GENDER_HINTS.get(name.lower())


def infer_entity_type(token: str, previous_token: str = "") -> str:
    token_lower = token.lower()
    prev_lower = previous_token.lower()

    if token_lower in LOCATION_WORDS or prev_lower in {"to", "at", "in", "near", "from"}:
        return "place"
    if token_lower in OBJECT_WORDS:
        return "object"
    return "object"


def infer_number(token: str, pos_tag: str | None = None) -> str:
    if pos_tag in {"NNS", "NNPS"} or token.lower() in {"they", "them", "these", "those"}:
        return "plural"
    return "singular"


def choose_best_candidate(candidates: Sequence[Dict]):
    if not candidates:
        return None
    return list(candidates)[-1]


def safe_join_tokens(tokens: Sequence[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r"\s+\)", ")", text)
    return text


def format_wsd_block(wsd_results: Sequence[Dict]) -> str:
    if not wsd_results:
        return "No ambiguous target words detected."

    lines: List[str] = []
    for result in wsd_results:
        lines.append(f'Word: {result["word"]}')
        lines.append("Possible meanings:")
        for sense in result["possible_senses"]:
            lines.append(f'  - {sense["label"]}: {sense["definition"]}')
        lines.append(f'Selected meaning: {result["selected_sense"]}')
        lines.append(f'Definition: {result["definition"]}')
        lines.append(f'Reason: {result["reason"]}')
        lines.append(f'Confidence: {result["confidence"]:.2f}')
        lines.append(f'Needs clarification: {result["needs_clarification"]}')
        lines.append("")
    return "\n".join(lines).strip()


def format_coref_block(coref_result: Dict) -> str:
    mappings = coref_result.get("mappings", [])
    if not mappings:
        return f'Resolved sentence: {coref_result.get("resolved_text", "")}\nMappings: None'

    lines = [f'Resolved sentence: {coref_result.get("resolved_text", "")}', "Mappings:"]
    for mapping in mappings:
        note = f' ({mapping["note"]})' if mapping.get("note") else ""
        lines.append(f'  - {mapping["pronoun"]} -> {mapping["resolved_to"]}{note}')
    return "\n".join(lines)


def format_memory_block(memory_state: Dict) -> str:
    lines = [f'Turn count: {memory_state.get("turn_counter", 0)}']
    lines.append(f'Known word senses: {memory_state.get("known_word_senses", [])}')
    lines.append(f'Pending clarification: {memory_state.get("pending_clarification")}')
    lines.append("Recent entities:")
    entities = memory_state.get("recent_entities", [])
    if not entities:
        lines.append("  - None")
    else:
        for entity in entities:
            lines.append(
                f'  - {entity.get("text")} [{entity.get("type")}, {entity.get("number")}]'
            )
    return "\n".join(lines)
