"""Main chatbot orchestration pipeline."""

from __future__ import annotations

from typing import Dict, Optional

from .coref import resolve_coreferences
from .memory import ConversationMemory
from .preprocess import normalize_text, pos_tag_text, tokenize_text
from .response_generator import generate_clarification_ack, generate_response
from .utils import (
    format_coref_block,
    format_memory_block,
    format_wsd_block,
    load_ambiguous_words,
    normalize_for_overlap,
)
from .wsd import disambiguate_text


class ContextAwareChatbot:
    """Small assignment-friendly chatbot with explainable NLP steps."""

    def __init__(self) -> None:
        self.memory = ConversationMemory()
        self.ambiguous_word_data = load_ambiguous_words()

    def _try_handle_clarification(self, user_text: str) -> Optional[Dict]:
        pending = self.memory.pending_clarification
        if not pending:
            return None

        user_tokens = set(normalize_for_overlap(tokenize_text(user_text)))
        best_option = None
        best_score = -1

        for option in pending.get("options", []):
            option_tokens = set(
                normalize_for_overlap(
                    option.get("label", "").split()
                    + option.get("definition", "").split()
                    + option.get("keywords", [])
                )
            )
            score = len(user_tokens & option_tokens)
            if score > best_score:
                best_score = score
                best_option = option

        short_answer = len(user_tokens) <= 4
        if not best_option or best_score <= 0 or (not short_answer and best_score < 2):
            return None

        stored_sense = {
            "word": pending["word"],
            "possible_senses": pending["options"],
            "selected_sense": best_option["label"],
            "definition": best_option["definition"],
            "reason": "Selected directly from the user's clarification answer.",
            "confidence": 0.95,
            "needs_clarification": False,
            "source": "user_clarification",
            "top_options": pending["options"],
        }
        self.memory.save_word_sense(pending["word"], stored_sense)
        self.memory.last_clarified_ambiguous_meaning = stored_sense
        self.memory.clear_pending_clarification()

        response = generate_clarification_ack(pending["word"], best_option)
        self.memory.update_history(
            user_text=user_text,
            bot_response=response,
            analysis={"clarification": stored_sense},
        )

        return {
            "normalized_text": normalize_text(user_text),
            "tokens": tokenize_text(user_text),
            "pos_tags": None,
            "wsd_results": [stored_sense],
            "coref_result": {"resolved_text": user_text, "mappings": [], "extracted_entities": []},
            "response": response,
            "memory_state": self.memory.debug_memory_state(),
            "display": self._build_display(
                normalize_text(user_text),
                tokenize_text(user_text),
                None,
                [stored_sense],
                {"resolved_text": user_text, "mappings": [], "extracted_entities": []},
                response,
            ),
        }

    def _update_memory(self, wsd_results: list, coref_result: Dict, user_text: str, bot_response: str) -> None:
        for entity in coref_result.get("extracted_entities", []):
            self.memory.add_entity(entity)

        pending_set = False
        for result in wsd_results:
            if result["needs_clarification"] and not pending_set:
                self.memory.set_pending_clarification(
                    {
                        "word": result["word"],
                        "options": result.get("top_options", []),
                    }
                )
                pending_set = True
            else:
                self.memory.save_word_sense(result["word"], result)

        if not pending_set:
            self.memory.clear_pending_clarification()

        self.memory.update_history(
            user_text=user_text,
            bot_response=bot_response,
            analysis={
                "wsd_results": wsd_results,
                "coref_result": coref_result,
            },
        )

    def _build_display(
        self,
        normalized_text: str,
        tokens: list,
        pos_tags,
        wsd_results: list,
        coref_result: Dict,
        response: str,
    ) -> str:
        pos_line = pos_tags if pos_tags is not None else "POS tagging unavailable"
        return (
            "\n=== INTERMEDIATE OUTPUTS ===\n"
            f"Normalized text: {normalized_text}\n"
            f"Tokens: {tokens}\n"
            f"POS tags: {pos_line}\n\n"
            "WSD Analysis:\n"
            f"{format_wsd_block(wsd_results)}\n\n"
            "Co-reference Analysis:\n"
            f"{format_coref_block(coref_result)}\n\n"
            "Memory Snapshot:\n"
            f"{format_memory_block(self.memory.debug_memory_state())}\n\n"
            f"Bot Response: {response}\n"
        )

    def process_input(self, user_text: str) -> Dict:
        clarification_result = self._try_handle_clarification(user_text)
        if clarification_result:
            return clarification_result

        normalized_text = normalize_text(user_text)
        tokens = tokenize_text(normalized_text)
        pos_tags = pos_tag_text(tokens)

        wsd_results = disambiguate_text(
            tokens=tokens,
            ambiguous_word_data=self.ambiguous_word_data,
            pos_tags=pos_tags,
            memory=self.memory,
        )
        coref_result = resolve_coreferences(user_text, self.memory)
        response = generate_response(user_text, wsd_results, coref_result, self.memory)

        self._update_memory(wsd_results, coref_result, user_text, response)

        return {
            "normalized_text": normalized_text,
            "tokens": tokens,
            "pos_tags": pos_tags,
            "wsd_results": wsd_results,
            "coref_result": coref_result,
            "response": response,
            "memory_state": self.memory.debug_memory_state(),
            "display": self._build_display(
                normalized_text,
                tokens,
                pos_tags,
                wsd_results,
                coref_result,
                response,
            ),
        }
