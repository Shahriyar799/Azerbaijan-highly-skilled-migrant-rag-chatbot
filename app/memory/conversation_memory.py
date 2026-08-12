from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass


@dataclass(frozen=True)
class ConversationTurn:
    user: str
    assistant: str


class ConversationMemory:
    """Bounded in-process memory, partitioned by an opaque session id.

    It is intentionally not a durable store.  Deployments needing multi-worker
    conversational continuity should provide a shared session store.
    """

    def __init__(self, max_turns: int = 5, max_sessions: int = 2_000) -> None:
        self.max_turns = max_turns
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, list[ConversationTurn]] = OrderedDict()
        self._languages: OrderedDict[str, str] = OrderedDict()
        self.eviction_count = 0

    def add_turn(self, session_id: str, user: str, assistant: str) -> None:
        history = self._sessions.setdefault(session_id, [])
        history.append(ConversationTurn(user=user, assistant=assistant))
        del history[:-self.max_turns]
        self._sessions.move_to_end(session_id)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
            self.eviction_count += 1

    def get_history(self, session_id: str) -> list[ConversationTurn]:
        history = self._sessions.get(session_id, [])
        if session_id in self._sessions:
            self._sessions.move_to_end(session_id)
        return history.copy()

    def get_text(self, session_id: str) -> str:
        return "\n".join(
            line
            for turn in self.get_history(session_id)
            for line in (f"User: {turn.user}", f"Assistant: {turn.assistant}")
        )

    def get_user_text(self, session_id: str) -> str:
        """History suitable for retrieval rewriting; assistant claims excluded."""
        return "\n".join(f"User: {turn.user}" for turn in self.get_history(session_id))

    def set_language(self, session_id: str, language: str) -> None:
        if language not in {"az", "en", "ru", "tr"}:
            return
        self._languages[session_id] = language
        self._languages.move_to_end(session_id)
        while len(self._languages) > self.max_sessions:
            self._languages.popitem(last=False)

    def get_language(self, session_id: str) -> str | None:
        language = self._languages.get(session_id)
        if language:
            self._languages.move_to_end(session_id)
        return language

    def clear(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
        self._languages.pop(session_id, None)
