"""Observed results, with provenance recorded separately from adoption feedback."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass

from .scoring import DEFAULT_Z

SCHEMA = """
CREATE TABLE IF NOT EXISTS outcome_events (
    id          INTEGER PRIMARY KEY,
    memory_id   TEXT NOT NULL REFERENCES memories(id),
    succeeded   INTEGER NOT NULL CHECK (succeeded IN (0, 1)),
    source      TEXT NOT NULL CHECK (length(trim(source)) > 0),
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outcomes_memory ON outcome_events(memory_id);
"""

OUTCOME_COUNTS_SQL = """
SELECT memory_id, SUM(succeeded) AS successes, COUNT(*) - SUM(succeeded) AS failures
FROM outcome_events
GROUP BY memory_id
"""


@dataclass(frozen=True)
class OutcomeRecord:
    """One observation attributed to a specific judgment."""

    succeeded: bool
    source: str
    created_at: float


def record_outcome(
    conn: sqlite3.Connection, memory_id: str, *, succeeded: bool, source: str,
) -> None:
    """Append an observed result only if the judgment exists."""
    if not isinstance(succeeded, bool):
        raise ValueError("succeeded must be a bool")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("source must be a non-empty string")
    with conn:
        cursor = conn.execute(
            """INSERT INTO outcome_events (memory_id, succeeded, source, created_at)
               SELECT id, ?, ?, ? FROM memories WHERE id = ?""",
            (int(succeeded), source, time.time(), memory_id),
        )
        if cursor.rowcount == 0:
            raise KeyError(f"No memory with id {memory_id!r}")


def get_outcomes(conn: sqlite3.Connection, memory_id: str) -> list[OutcomeRecord]:
    """Return a judgment's observations in the order they were recorded."""
    rows = conn.execute(
        "SELECT succeeded, source, created_at FROM outcome_events WHERE memory_id = ? ORDER BY id",
        (memory_id,),
    )
    return [OutcomeRecord(bool(succeeded), source, created_at)
            for succeeded, source, created_at in rows]


def outcome_score(successes: int, failures: int) -> float:
    """Signed outcome evidence, neutral for a tie or a judgment with no observations.

    This is the Wilson lower bound for the success proportion minus its counterpart
    for the failure proportion. The equal margins of error cancel in the difference.
    """
    return (successes - failures) / (successes + failures + DEFAULT_Z**2)
