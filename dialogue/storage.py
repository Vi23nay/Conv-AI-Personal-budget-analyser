"""Member 3: SQLite session persistence for multi-turn conversation state."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from shared.config import get_config
from shared.schemas import DialogueState


class SessionStore:
    """Persists and retrieves DialogueState snapshots in SQLite."""

    def __init__(self, db_path: Path | None = None) -> None:
        cfg = get_config()
        self.db_path = db_path or cfg.session_db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        """Use a transactional connection and always release its file handle."""
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    state_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def load(self, session_id: str) -> DialogueState:
        """Load existing session state or return a fresh DialogueState."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return DialogueState(session_id=session_id)
        payload = json.loads(row[0])
        return DialogueState.from_dict(payload)

    def save(self, state: DialogueState) -> None:
        """Persist the current DialogueState to SQLite."""
        now = datetime.now(timezone.utc).isoformat()
        serialized = json.dumps(state.to_dict())
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, state_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (state.session_id, serialized, now),
            )
            conn.commit()

    def delete(self, session_id: str) -> None:
        """Remove a session from storage."""
        with self._connection() as conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()

    def list_sessions(self) -> list[str]:
        """Return all stored session IDs ordered by most recently updated."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT session_id FROM sessions ORDER BY updated_at DESC"
            ).fetchall()
        return [row[0] for row in rows]
