from __future__ import annotations

import json
import sqlite3
import struct
import time
import uuid
from typing import Any

import numpy as np

from . import outcomes
from .scoring import utility_score


def _serialize_vector(vec: np.ndarray) -> bytes:
    """Pack float32 vector into bytes."""
    return struct.pack(f"{len(vec)}f", *vec)


def _deserialize_vector(data: bytes) -> np.ndarray:
    """Unpack bytes into float32 vector."""
    return np.frombuffer(data, dtype=np.float32)


def validate_scope(scope: dict[str, str] | None) -> dict[str, str]:
    """Return the exact-match conditions, treating an omitted scope as global."""
    if scope is None:
        return {}
    if not isinstance(scope, dict) or any(
        not isinstance(term, str) or not term.strip()
        for pair in scope.items()
        for term in pair
    ):
        raise ValueError("scope must be a dict of non-empty string keys and values")
    return scope.copy()


_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id          TEXT PRIMARY KEY,
    trigger     TEXT NOT NULL,
    judgment    TEXT NOT NULL,
    reasoning   TEXT NOT NULL,
    domain      TEXT,
    metadata    TEXT DEFAULT '{}',
    embedding   BLOB NOT NULL,
    created_at  REAL NOT NULL,
    utility_score REAL DEFAULT 0.0,
    adoption_count  INTEGER DEFAULT 0,
    correction_count INTEGER DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_memories_domain ON memories(domain);

CREATE TABLE IF NOT EXISTS verification_events (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    memory_id       TEXT NOT NULL REFERENCES memories(id),
    adopted         INTEGER NOT NULL,
    user_correction TEXT,
    created_at      REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_memory ON verification_events(memory_id);

CREATE TABLE IF NOT EXISTS memory_scopes (
    memory_id   TEXT PRIMARY KEY REFERENCES memories(id),
    scope       TEXT NOT NULL,
    supersedes  TEXT REFERENCES memories(id)
);
CREATE INDEX IF NOT EXISTS idx_scopes_parent ON memory_scopes(supersedes);
"""

_RECORD_COLUMNS = """
    m.id, m.trigger, m.judgment, m.reasoning, m.domain, m.metadata, m.created_at,
    m.utility_score, m.adoption_count, m.correction_count, s.scope, s.supersedes
"""
_MEMORY_FROM = "FROM memories m LEFT JOIN memory_scopes s ON s.memory_id = m.id"


def _decode_record(row: sqlite3.Row) -> dict[str, Any]:
    record = dict(row)
    record["metadata"] = json.loads(record["metadata"] or "{}")
    record["scope"] = json.loads(record["scope"] or "{}")
    return record


class Storage:
    """SQLite-backed storage for episodic memories with vector search."""

    def __init__(self, db_path: str = ":memory:"):
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(_SCHEMA + outcomes.SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def insert(
        self,
        memory_id: str,
        trigger: str,
        judgment: str,
        reasoning: str,
        embedding: np.ndarray,
        domain: str | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        scope: dict[str, str] | None = None,
        supersedes: str | None = None,
    ) -> None:
        required = validate_scope(scope)
        with self._conn:
            if supersedes is not None:
                # Serialize sibling checks with the write, including across processes.
                self._conn.execute("BEGIN IMMEDIATE")
                self._check_revision(supersedes, required, domain)
            self._conn.execute(
                """INSERT INTO memories (id, trigger, judgment, reasoning, domain,
                   metadata, embedding, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (memory_id, trigger, judgment, reasoning, domain, json.dumps(metadata or {}),
                 _serialize_vector(embedding), time.time()),
            )
            if required or supersedes is not None:
                self._conn.execute(
                    "INSERT INTO memory_scopes (memory_id, scope, supersedes) VALUES (?, ?, ?)",
                    (memory_id, json.dumps(required), supersedes),
                )

    def _check_revision(self, parent_id: str, scope: dict[str, str], domain: str | None) -> None:
        parent = self.get(parent_id)
        if parent is None:
            raise KeyError(f"No memory with id {parent_id!r}")
        if parent["domain"] != domain or not parent["scope"].items() <= scope.items():
            raise ValueError("A revision must preserve the parent's domain and scope conditions")

        siblings = self._conn.execute(
            "SELECT memory_id, scope FROM memory_scopes WHERE supersedes = ?", (parent_id,),
        )
        for sibling_id, saved_scope in siblings:
            sibling = json.loads(saved_scope)
            if all(key not in scope or scope[key] == value for key, value in sibling.items()):
                raise ValueError(
                    f"Scope overlaps existing revision {sibling_id!r}. Siblings must be "
                    "mutually exclusive. To refine that revision, use its ID."
                )

    def _eligible_records(
        self,
        scope: dict[str, str] | None,
        *,
        domain: str | None = None,
        with_embedding: bool = False,
        rank_by_outcome: bool = False,
    ) -> list[dict[str, Any]]:
        context = validate_scope(scope)
        columns = _RECORD_COLUMNS
        tables = _MEMORY_FROM
        if with_embedding:
            columns += ", m.embedding"
        if rank_by_outcome:
            columns += ", COALESCE(o.successes, 0) successes, COALESCE(o.failures, 0) failures"
            tables += f" LEFT JOIN ({outcomes.OUTCOME_COUNTS_SQL}) o ON o.memory_id = m.id"
        sql = f"SELECT {columns} {tables}"
        params: tuple[str, ...] = ()
        if domain:
            sql += " WHERE m.domain = ?"
            params = (domain,)

        matching = []
        replaced = set()
        for row in self._conn.execute(sql, params):
            record = _decode_record(row)
            if record["scope"].items() <= context.items():
                matching.append(record)
                replaced.add(record["supersedes"])
        # A matching descendant also matches every ancestor's conditions.
        # This suppresses the entire outdated path before any similarity cutoff.
        return [record for record in matching if record["id"] not in replaced]

    def knn_search(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        domain: str | None = None,
        min_score: float = 0.0,
        use_utility: bool = False,
        utility_weight: float = 0.5,
        *,
        scope: dict[str, str] | None = None,
        rank_by_outcome: bool = False,
    ) -> list[dict[str, Any]]:
        """Rank the judgments that remain applicable in this context.

        When ``use_utility`` is set, results are ranked by
        ``sim * (1 + utility_weight * utility_score)`` so judgments that
        proved useful surface above equally-relevant ones. The ``min_score``
        gate still applies to the raw cosine similarity, so utility can never
        pull a semantically irrelevant memory past the threshold.
        With ``rank_by_outcome``, the adjustment uses observed successes and
        failures, leaving judgments with no reported results at their raw score.

        For small to medium stores (<10K records) this is fast enough.
        At scale, swap to sqlite-vec or pgvector.
        """
        scored: list[tuple[float, dict[str, Any]]] = []
        records = self._eligible_records(
            scope, domain=domain, with_embedding=True, rank_by_outcome=rank_by_outcome,
        )
        for record in records:
            stored_vec = _deserialize_vector(record["embedding"])
            sim = float(np.dot(query_vec, stored_vec))
            if sim < min_score:
                continue
            utility = record["utility_score"]
            rank_score = sim * (1.0 + utility_weight * utility) if use_utility else sim
            if rank_by_outcome:
                score = outcomes.outcome_score(record["successes"], record["failures"])
                rank_score = sim + abs(sim) * utility_weight * score
            scored.append((
                rank_score,
                {
                    "id": record["id"],
                    "trigger": record["trigger"],
                    "judgment": record["judgment"],
                    "reasoning": record["reasoning"],
                    "domain": record["domain"],
                    "metadata": record["metadata"],
                    "scope": record["scope"],
                    "supersedes": record["supersedes"],
                    "distance": 1.0 - sim,
                    "utility_score": utility,
                },
            ))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [s[1] for s in scored[:top_k]]

    def get(self, memory_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            f"SELECT {_RECORD_COLUMNS} {_MEMORY_FROM} WHERE m.id = ?",
            (memory_id,),
        ).fetchone()
        if row is None:
            return None
        return _decode_record(row)

    def record_outcome(self, memory_id: str, *, succeeded: bool, source: str) -> None:
        outcomes.record_outcome(self._conn, memory_id, succeeded=succeeded, source=source)

    def get_outcomes(self, memory_id: str) -> list[outcomes.OutcomeRecord]:
        return outcomes.get_outcomes(self._conn, memory_id)

    def record_verification(
        self,
        memory_id: str,
        adopted: bool,
        user_correction: str | None = None,
    ) -> None:
        now = time.time()
        self._conn.execute(
            "INSERT INTO verification_events (memory_id, adopted, user_correction, created_at) "
            "VALUES (?, ?, ?, ?)",
            (memory_id, int(adopted), user_correction, now),
        )

        # Bump the relevant counter, then recompute the confidence-weighted
        # utility from the new totals. We compute in Python (Wilson lower
        # bound) rather than inline SQL so the scoring logic lives in one
        # place and is unit-testable on its own.
        column = "adoption_count" if adopted else "correction_count"
        self._conn.execute(
            f"UPDATE memories SET {column} = {column} + 1 WHERE id = ?",
            (memory_id,),
        )
        row = self._conn.execute(
            "SELECT adoption_count, correction_count FROM memories WHERE id = ?",
            (memory_id,),
        ).fetchone()
        if row is not None:
            new_utility = utility_score(row[0], row[1])
            self._conn.execute(
                "UPDATE memories SET utility_score = ? WHERE id = ?",
                (new_utility, memory_id),
            )
        self._conn.commit()

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        return row[0] if row else 0

    def get_all(self, *, scope: dict[str, str] | None = None) -> list[dict[str, Any]]:
        return self._eligible_records(scope)

    def generate_id(self) -> str:
        return "mem_" + uuid.uuid4().hex[:12]
