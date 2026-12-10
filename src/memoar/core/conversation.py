"""Multi-turn conversation memory, LRU session store, and standalone query rewriting."""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

from memoar.config import DEFAULT_OLLAMA_MODEL, DEFAULT_OLLAMA_URL
from memoar.core.generation import LLMConfig, call_llm, call_ollama, resolve_llm_config

DEFAULT_MAX_TURNS = 6
DEFAULT_MAX_CHARS = 4000
DEFAULT_MAX_SESSIONS = 64

_REWRITE_PREFIX_RE = re.compile(
    r"^(?:standalone\s+query|rewritten\s+query|search\s+query|query)\s*:\s*",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConversationTurn:
    """Single user/tutor exchange recorded in conversation memory."""

    question: str
    answer: str
    rewritten_query: str | None = None
    citations: list[str] = field(default_factory=list)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def format_pair(self) -> str:
        """Render this turn as compact User/Tutor lines."""
        return f"User: {self.question.strip()}\nTutor: {self.answer.strip()}"

    def to_dict(self) -> dict[str, object]:
        """Serialize turn fields to a JSON-friendly dictionary."""
        return {
            "question": self.question,
            "answer": self.answer,
            "rewritten_query": self.rewritten_query,
            "citations": list(self.citations),
            "timestamp": self.timestamp,
        }


class ConversationMemory:
    """Dual-bounded sliding-window conversation history (by turn count and character budget)."""

    def __init__(
        self,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> None:
        if max_turns < 0:
            raise ValueError(f"max_turns must be >= 0, got {max_turns}")
        if max_chars < 0:
            raise ValueError(f"max_chars must be >= 0, got {max_chars}")
        self.max_turns = max_turns
        self.max_chars = max_chars
        self._turns: list[ConversationTurn] = []

    @property
    def turns(self) -> list[ConversationTurn]:
        """Return a shallow copy of retained turns in chronological order."""
        return list(self._turns)

    def __len__(self) -> int:
        return len(self._turns)

    def append(
        self,
        question: str,
        answer: str,
        *,
        rewritten_query: str | None = None,
        citations: Sequence[str] = (),
        timestamp: str | None = None,
    ) -> ConversationTurn:
        """Append a turn and evict oldest turns to stay within max_turns and max_chars."""
        turn = ConversationTurn(
            question=question.strip(),
            answer=answer.strip(),
            rewritten_query=rewritten_query,
            citations=list(citations),
            timestamp=timestamp or datetime.now(timezone.utc).isoformat(),
        )
        if self.max_turns == 0 or self.max_chars == 0:
            self._turns.clear()
            return turn

        self._turns.append(turn)
        self._evict_to_budget()
        return turn

    def _evict_to_budget(self) -> None:
        while len(self._turns) > self.max_turns:
            self._turns.pop(0)

        while len(self._turns) > 1 and len(self.format_history()) > self.max_chars:
            self._turns.pop(0)

        if len(self._turns) == 1 and len(self.format_history()) > self.max_chars:
            # Preserve the most recent turn by truncating its answer to fit max_chars.
            latest = self._turns[0]
            prefix = f"User: {latest.question}\nTutor: "
            available = max(0, self.max_chars - len(prefix))
            truncated_answer = (
                latest.answer[: max(0, available - 3)].rstrip() + "..."
                if available >= 4
                else latest.answer[:available]
            )
            self._turns[0] = ConversationTurn(
                question=latest.question,
                answer=truncated_answer,
                rewritten_query=latest.rewritten_query,
                citations=latest.citations,
                timestamp=latest.timestamp,
            )

    def format_history(self) -> str:
        """Render retained turns as compact User/Tutor blocks separated by blank lines."""
        return "\n\n".join(turn.format_pair() for turn in self._turns)

    def clear(self) -> None:
        """Remove all recorded turns."""
        self._turns.clear()


class SessionStore:
    """Thread-safe in-memory LRU store mapping session_id to ConversationMemory."""

    def __init__(
        self,
        *,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
        max_turns: int = DEFAULT_MAX_TURNS,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> None:
        if max_sessions <= 0:
            raise ValueError(f"max_sessions must be > 0, got {max_sessions}")
        self.max_sessions = max_sessions
        self.max_turns = max_turns
        self.max_chars = max_chars
        self._sessions: OrderedDict[str, ConversationMemory] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def _validate_session_id(session_id: str) -> str:
        cleaned = session_id.strip()
        if not cleaned:
            raise ValueError("session_id must not be empty.")
        return cleaned

    def get_or_create(self, session_id: str) -> ConversationMemory:
        """Return existing session memory (refreshing LRU) or create a new one."""
        sid = self._validate_session_id(session_id)
        with self._lock:
            if sid in self._sessions:
                self._sessions.move_to_end(sid)
                return self._sessions[sid]

            memory = ConversationMemory(
                max_turns=self.max_turns,
                max_chars=self.max_chars,
            )
            self._sessions[sid] = memory
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
            return memory

    def get_history(self, session_id: str) -> list[ConversationTurn]:
        """Return retained turns for session_id (empty list if session does not exist)."""
        sid = self._validate_session_id(session_id)
        with self._lock:
            memory = self._sessions.get(sid)
            if memory is None:
                return []
            self._sessions.move_to_end(sid)
            return memory.turns

    def clear(self, session_id: str | None = None) -> int:
        """Clear one session (or all sessions if session_id is None). Return count cleared."""
        with self._lock:
            if session_id is None:
                count = len(self._sessions)
                self._sessions.clear()
                return count
            sid = self._validate_session_id(session_id)
            removed = self._sessions.pop(sid, None)
            return 1 if removed is not None else 0

    def list_sessions(self) -> list[dict[str, object]]:
        """Return active sessions and their retained turn counts."""
        with self._lock:
            return [
                {
                    "session_id": sid,
                    "turn_count": len(memory),
                }
                for sid, memory in self._sessions.items()
            ]


def _clean_rewritten_query(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    cleaned = _REWRITE_PREFIX_RE.sub("", first_line).strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {'"', "'", "`"}:
        cleaned = cleaned[1:-1].strip()
    cleaned = _REWRITE_PREFIX_RE.sub("", cleaned).strip()
    return cleaned


def rewrite_standalone_query(
    question: str,
    history: Sequence[ConversationTurn] | str | None,
    *,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    llm_config: LLMConfig | None = None,
) -> str:
    """Rewrite a follow-up question into a self-contained search query using conversation history."""
    raw_question = question.strip()
    if not raw_question:
        return question

    if history is None:
        return raw_question
    if isinstance(history, str):
        history_text = history.strip()
    else:
        history_text = "\n\n".join(turn.format_pair() for turn in history).strip()

    if not history_text:
        return raw_question

    prompt = (
        "Rewrite the follow-up question into a single standalone search query that resolves all "
        "pronouns, ellipsis, and references using the conversation history.\n"
        "Rules:\n"
        "- Do NOT answer the question.\n"
        "- Preserve specific technical terms, identifiers, and topic names from the history.\n"
        "- Output ONLY the rewritten standalone query on a single line with no quotes or prefix.\n\n"
        f"Conversation History:\n{history_text}\n\n"
        f"Follow-up Question: {raw_question}\n"
        "Standalone Query:"
    )

    if llm_config is not None and llm_config.provider != "ollama":
        rewritten, err = call_llm(prompt, llm_config)
    else:
        cfg = resolve_llm_config(llm_config, ollama_model=ollama_model, ollama_url=ollama_url)
        rewritten, err = call_ollama(prompt, cfg.model, cfg.url)
    if err is not None or not rewritten:
        return raw_question

    cleaned = _clean_rewritten_query(rewritten)
    return cleaned or raw_question
