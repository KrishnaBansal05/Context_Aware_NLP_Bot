"""Simple rule-based co-reference resolution using memory."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from .preprocess import pos_tag_text
from .utils import (
    COMMON_SENTENCE_STARTERS,
    DEMONSTRATIVE_PRONOUNS,
    LOCATION_PRONOUNS,
    NON_PERSON_PRONOUNS,
    OBJECT_WORDS,
    PERSON_PRONOUNS,
    PLURAL_PRONOUNS,
    LOCATION_WORDS,
    choose_best_candidate,
    guess_gender,
    infer_entity_type,
    infer_number,
    safe_join_tokens,
    simple_sentence_split,
)


TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def _extract_entities(sentence: str) -> List[Dict]:
    tokens = TOKEN_PATTERN.findall(sentence)
    pos_tags = pos_tag_text(tokens) or []
    pos_lookup = {index: tag for index, (_, tag) in enumerate(pos_tags)}

    entities: List[Dict] = []
    seen_spans: set = set()
    index = 0

    while index < len(tokens):
        token = tokens[index]
        if token.isalpha() and token[0].isupper() and token not in COMMON_SENTENCE_STARTERS:
            parts = [token]
            next_index = index + 1
            while next_index < len(tokens) and tokens[next_index].istitle():
                parts.append(tokens[next_index])
                next_index += 1
            text = " ".join(parts)
            span = (index, next_index)
            seen_spans.add(span)
            entities.append(
                {
                    "text": text,
                    "type": "person",
                    "gender": guess_gender(text.split()[0]),
                    "number": "plural" if len(parts) > 1 else "singular",
                }
            )
            index = next_index
            continue
        index += 1

    for index, token in enumerate(tokens):
        pos_tag = pos_lookup.get(index)
        previous_token = tokens[index - 1] if index > 0 else ""
        if not token.isalpha():
            continue
        if any(start <= index < end for start, end in seen_spans):
            continue
        looks_like_noun = pos_tag in {"NN", "NNS"}
        heuristic_noun = (
            pos_tag is None
            and token.lower() not in {"the", "a", "an"}
            and token.lower() not in PERSON_PRONOUNS | NON_PERSON_PRONOUNS | PLURAL_PRONOUNS
            and (
                previous_token.lower() in {"the", "a", "an", "to", "at", "in", "near", "my", "your", "his", "her"}
                or token.lower() in LOCATION_WORDS
                or token.lower() in OBJECT_WORDS
            )
        )
        if not looks_like_noun and not heuristic_noun:
            continue
        entity_type = infer_entity_type(token, previous_token)
        entities.append(
            {
                "text": token,
                "type": entity_type,
                "gender": None,
                "number": infer_number(token, pos_tag),
            }
        )

    unique_entities = []
    seen_keys = set()
    for entity in entities:
        key = (entity["text"].lower(), entity["type"])
        if key not in seen_keys:
            unique_entities.append(entity)
            seen_keys.add(key)
    return unique_entities


def _candidate_note(candidates: Sequence[Dict], resolved: Optional[Dict]) -> str:
    if not resolved:
        return "no suitable antecedent was found"
    if len(candidates) > 1:
        return "chosen using the nearest matching entity rule; this is still somewhat uncertain"
    return "chosen using the nearest matching entity rule"


def _resolve_person_pronoun(
    pronoun: str,
    entities: Sequence[Dict],
    last_subject: Optional[str] = None,
) -> Tuple[Optional[Dict], List[Dict]]:
    pronoun_lower = pronoun.lower()
    target_gender = None
    if pronoun_lower in {"he", "him", "his"}:
        target_gender = "male"
    elif pronoun_lower in {"she", "her", "hers"}:
        target_gender = "female"

    candidates = [entity for entity in entities if entity.get("type") == "person"]

    if target_gender:
        gender_matches = [
            entity
            for entity in candidates
            if entity.get("gender") in {None, target_gender}
        ]
        if gender_matches:
            candidates = gender_matches

    if pronoun_lower in {"him", "her"} and last_subject:
        non_subject_candidates = [
            entity for entity in candidates if entity.get("text") != last_subject
        ]
        if non_subject_candidates:
            candidates = non_subject_candidates

    return choose_best_candidate(candidates), candidates


def _resolve_non_person(
    pronoun: str,
    entities: Sequence[Dict],
) -> Tuple[Optional[Dict], List[Dict]]:
    pronoun_lower = pronoun.lower()

    if pronoun_lower in NON_PERSON_PRONOUNS:
        candidates = [
            entity
            for entity in entities
            if entity.get("type") != "person" and entity.get("number") == "singular"
        ]
        return choose_best_candidate(candidates), candidates

    if pronoun_lower in PLURAL_PRONOUNS:
        candidates = [entity for entity in entities if entity.get("number") == "plural"]
        return choose_best_candidate(candidates), candidates

    if pronoun_lower in LOCATION_PRONOUNS:
        candidates = [entity for entity in entities if entity.get("type") == "place"]
        return choose_best_candidate(candidates), candidates

    if pronoun_lower in DEMONSTRATIVE_PRONOUNS:
        candidates = [
            entity for entity in entities if entity.get("type") in {"object", "place"}
        ]
        return choose_best_candidate(candidates), candidates

    return None, []


def _surface_form_for_resolution(pronoun: str, resolved: Optional[Dict]) -> str:
    if not resolved:
        return pronoun

    text = resolved["text"]
    token_lower = pronoun.lower()
    simple_common_noun = text.islower() and " " not in text

    if token_lower == "there":
        return f'at the {text}' if simple_common_noun else f'at {text}'
    if token_lower == "it":
        return f'the {text}' if simple_common_noun else text
    return text


def resolve_coreferences(text: str, memory) -> Dict:
    """Resolve simple references using current text and conversation memory."""

    prior_entities = list(memory.get_recent_entities(limit=12))
    working_entities = list(prior_entities)
    extracted_entities: List[Dict] = []
    mappings: List[Dict] = []
    resolved_sentences: List[str] = []

    for sentence in simple_sentence_split(text):
        sentence_entities = _extract_entities(sentence)
        extracted_entities.extend(sentence_entities)
        working_entities.extend(sentence_entities)

        tokens = TOKEN_PATTERN.findall(sentence)
        rebuilt_tokens: List[str] = []
        current_subject: Optional[str] = None

        for token in tokens:
            token_lower = token.lower()

            if token_lower in PERSON_PRONOUNS:
                resolved, candidates = _resolve_person_pronoun(
                    token, working_entities, current_subject
                )
                replacement = _surface_form_for_resolution(token, resolved)
                if token_lower in {"he", "she"} and resolved:
                    current_subject = resolved["text"]
                if resolved and replacement != token:
                    note = _candidate_note(candidates, resolved)
                    mappings.append(
                        {
                            "pronoun": token,
                            "resolved_to": replacement,
                            "note": note,
                        }
                    )
                rebuilt_tokens.append(replacement)
                continue

            if token_lower in NON_PERSON_PRONOUNS | PLURAL_PRONOUNS | LOCATION_PRONOUNS | DEMONSTRATIVE_PRONOUNS:
                resolved, candidates = _resolve_non_person(token, working_entities)
                replacement = _surface_form_for_resolution(token, resolved)
                if resolved and replacement != token:
                    note = _candidate_note(candidates, resolved)
                    mappings.append(
                        {
                            "pronoun": token,
                            "resolved_to": replacement,
                            "note": note,
                        }
                    )
                rebuilt_tokens.append(replacement)
                continue

            rebuilt_tokens.append(token)

        resolved_sentences.append(safe_join_tokens(rebuilt_tokens))

    return {
        "resolved_text": " ".join(resolved_sentences),
        "mappings": mappings,
        "extracted_entities": extracted_entities,
    }
