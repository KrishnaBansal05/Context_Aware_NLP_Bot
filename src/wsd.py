"""Word Sense Disambiguation using a simplified Lesk-style approach."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from nltk.corpus import wordnet as wn

from .utils import get_stopwords, normalize_for_overlap


def _pos_for_wordnet(tag: Optional[str]) -> Optional[str]:
    if not tag:
        return None
    if tag.startswith("N"):
        return wn.NOUN
    if tag.startswith("V"):
        return wn.VERB
    if tag.startswith("J"):
        return wn.ADJ
    if tag.startswith("R"):
        return wn.ADV
    return None


def _fallback_synsets(word: str, ambiguous_word_data: Dict) -> List[Dict]:
    entries = ambiguous_word_data.get(word, {}).get("fallback_senses", [])
    fallback_results = []
    for index, entry in enumerate(entries, start=1):
        fallback_results.append(
            {
                "id": f"{word}.fallback.{index}",
                "label": entry["label"],
                "definition": entry["definition"],
                "examples": [],
                "keywords": entry.get("keywords", []),
            }
        )
    return fallback_results


def _wordnet_synsets(word: str, pos_tag: Optional[str]) -> List[Dict]:
    wn_pos = _pos_for_wordnet(pos_tag)
    try:
        synsets = wn.synsets(word, pos=wn_pos) if wn_pos else wn.synsets(word)
    except LookupError:
        return []

    results = []
    for synset in synsets:
        results.append(
            {
                "id": synset.name(),
                "label": synset.lemmas()[0].name().replace("_", " "),
                "definition": synset.definition(),
                "examples": synset.examples(),
                "keywords": [lemma.name().replace("_", " ") for lemma in synset.lemmas()],
            }
        )
    return results


def _build_signature(sense: Dict) -> List[str]:
    signature_tokens = []
    signature_tokens.extend(sense["definition"].split())
    for example in sense.get("examples", []):
        signature_tokens.extend(example.split())
    for keyword in sense.get("keywords", []):
        signature_tokens.extend(keyword.split())
    return normalize_for_overlap(signature_tokens)


def simplified_lesk(
    word: str,
    sentence_tokens: Sequence[str],
    ambiguous_word_data: Dict,
    pos_tag: Optional[str] = None,
    prior_sense: Optional[Dict] = None,
) -> Dict:
    """A transparent, manual simplified Lesk implementation."""

    sentence_context = [
        token for token in normalize_for_overlap(sentence_tokens) if token != word.lower()
    ]
    context_set = set(sentence_context)
    _ = get_stopwords()

    wordnet_senses = _wordnet_synsets(word, pos_tag)
    wordnet_scored = []
    for sense in wordnet_senses:
        signature = _build_signature(sense)
        overlap = sorted(set(signature) & context_set)
        score = len(overlap)
        wordnet_scored.append({"sense": sense, "score": score, "overlap": overlap})

    fallback_senses = _fallback_synsets(word, ambiguous_word_data)
    scored_senses = []
    for sense in fallback_senses:
        signature = _build_signature(sense)
        overlap = sorted(set(signature) & context_set)
        score = len(overlap)
        scored_senses.append({"sense": sense, "score": score, "overlap": overlap})

    scored_senses.sort(key=lambda item: item["score"], reverse=True)
    wordnet_scored.sort(key=lambda item: item["score"], reverse=True)

    using_fallback = bool(scored_senses)
    if not scored_senses:
        scored_senses = wordnet_scored

    selected = scored_senses[0] if scored_senses else None
    second_best = scored_senses[1] if len(scored_senses) > 1 else None

    needs_clarification = False
    reason_parts = []

    if not selected:
        return {
            "word": word,
            "possible_senses": [],
            "selected_sense": "No sense available",
            "definition": "No definition available.",
            "reason": "No WordNet or fallback sense information was available.",
            "confidence": 0.0,
            "needs_clarification": True,
            "source": "none",
        }

    overlap_words = selected["overlap"]
    if overlap_words:
        reason_parts.append(f'Overlap words with context: {", ".join(overlap_words)}.')
    else:
        reason_parts.append("No strong overlap words were found in the context.")

    if second_best and selected["score"] == second_best["score"]:
        needs_clarification = True
        reason_parts.append("The top two senses received the same overlap score.")
    elif selected["score"] == 0:
        needs_clarification = True
        reason_parts.append("The sentence is too short or too general for a confident Lesk decision.")

    if prior_sense and selected["score"] == 0:
        selected_sense = prior_sense
        reason_parts.append("The bot also considered the previously selected sense from conversation memory.")
        confidence = 0.45
    else:
        selected_sense = selected["sense"]
        denominator = max(len(context_set), 1)
        base_confidence = selected["score"] / denominator
        if selected["score"] > 0 and not needs_clarification:
            confidence = min(0.95, 0.55 + base_confidence)
        elif selected["score"] > 0:
            confidence = min(0.65, 0.35 + base_confidence)
        else:
            confidence = 0.25

    if wordnet_scored:
        reason_parts.append("WordNet synsets were checked as the main lexical resource.")
    if using_fallback:
        reason_parts.append("A simplified assignment sense inventory was used for clearer student-friendly labels.")
    elif not wordnet_scored:
        reason_parts.append("Fallback sense inventory was used because WordNet data was unavailable locally.")

    return {
        "word": word,
        "possible_senses": [
            {"label": item["sense"]["label"], "definition": item["sense"]["definition"]}
            for item in scored_senses
        ],
        "selected_sense": selected_sense["label"],
        "definition": selected_sense["definition"],
        "reason": " ".join(reason_parts),
        "confidence": confidence,
        "needs_clarification": needs_clarification,
        "source": "wordnet+fallback_labels" if using_fallback and wordnet_scored else ("fallback" if using_fallback else "wordnet"),
        "top_options": [
            {
                "label": item["sense"]["label"],
                "definition": item["sense"]["definition"],
                "keywords": item["sense"].get("keywords", []),
            }
            for item in scored_senses[:2]
        ],
    }


def disambiguate_text(
    tokens: Sequence[str],
    ambiguous_word_data: Dict,
    pos_tags: Optional[Sequence[tuple]] = None,
    memory=None,
) -> List[Dict]:
    results = []
    pos_lookup = {token.lower(): tag for token, tag in pos_tags} if pos_tags else {}

    for token in tokens:
        token_lower = token.lower()
        if token_lower not in ambiguous_word_data:
            continue

        prior_sense = memory.get_word_sense(token_lower) if memory else None
        result = simplified_lesk(
            word=token_lower,
            sentence_tokens=tokens,
            ambiguous_word_data=ambiguous_word_data,
            pos_tag=pos_lookup.get(token_lower),
            prior_sense=prior_sense,
        )
        results.append(result)

    return results
