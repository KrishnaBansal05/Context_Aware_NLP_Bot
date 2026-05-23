"""Simple preprocessing helpers for the assignment."""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

import nltk


def normalize_text(text: str) -> str:
    """Lower-noise normalization without removing useful meaning."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    return cleaned


def tokenize_text(text: str) -> List[str]:
    """Tokenize text using NLTK when possible, otherwise use a regex fallback."""
    try:
        return nltk.word_tokenize(text)
    except LookupError:
        return re.findall(r"\w+|[^\w\s]", text)


def pos_tag_text(tokens: Sequence[str]) -> Optional[List[Tuple[str, str]]]:
    """Return POS tags if the model is available; otherwise return None."""
    if not tokens:
        return []

    try:
        return nltk.pos_tag(list(tokens))
    except LookupError:
        return None
