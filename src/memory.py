"""Conversation memory for entities, senses, and turn history."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ConversationMemory:
    """Keeps the state needed for a small context-aware chatbot."""

    entities: List[Dict] = field(default_factory=list)
    word_senses: Dict[str, Dict] = field(default_factory=dict)
    history: List[Dict] = field(default_factory=list)
    last_clarified_ambiguous_meaning: Optional[Dict] = None
    pending_clarification: Optional[Dict] = None
    turn_counter: int = 0

    def update_history(self, user_text: str, bot_response: str, analysis: Optional[Dict] = None) -> None:
        self.turn_counter += 1
        self.history.append(
            {
                "turn": self.turn_counter,
                "user": user_text,
                "bot": bot_response,
                "analysis": analysis or {},
            }
        )

    def add_entity(self, entity: Dict) -> None:
        if not entity.get("text"):
            return

        entry = dict(entity)
        entry.setdefault("turn", self.turn_counter + 1)
        entry.setdefault("number", "singular")
        self.entities.append(entry)

    def get_recent_entities(self, limit: int = 10, entity_type: Optional[str] = None) -> List[Dict]:
        entities = self.entities[-limit:]
        if entity_type:
            entities = [entity for entity in entities if entity.get("type") == entity_type]
        return entities

    def save_word_sense(self, word: str, sense_info: Dict) -> None:
        self.word_senses[word.lower()] = sense_info

    def get_word_sense(self, word: str) -> Optional[Dict]:
        return self.word_senses.get(word.lower())

    def set_pending_clarification(self, clarification_info: Optional[Dict]) -> None:
        self.pending_clarification = clarification_info

    def clear_pending_clarification(self) -> None:
        self.pending_clarification = None

    def debug_memory_state(self) -> Dict:
        recent_history = self.history[-3:]
        recent_entities = self.entities[-6:]
        return {
            "turn_counter": self.turn_counter,
            "recent_entities": recent_entities,
            "known_word_senses": list(self.word_senses.keys()),
            "pending_clarification": self.pending_clarification,
            "last_clarified_ambiguous_meaning": self.last_clarified_ambiguous_meaning,
            "recent_history": recent_history,
        }
