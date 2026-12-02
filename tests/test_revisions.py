"""Scope-sensitive recall through the public API, using only offline embeddings."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from episodic_memory import EpisodicMemory


def test_prd_correction_applies_only_to_the_matching_review(memory):
    trigger = "Review a change to the order status"
    original = memory.store(
        trigger, "Review the new transitions", "The transition table describes the change",
        domain="product", metadata={"ticket": "PRD-12"},
    )
    scope = {"project": "orders", "change": "state-transition"}
    revised = memory.revise(
        original,
        judgment="Also check how existing orders move to the new statuses",
        reasoning="The last migration missed orders already in progress",
        scope=scope,
    )

    for context, expected in [
        (dict(scope, environment="staging"), revised),
        ({"project": "orders", "change": "copy"}, original),
        ({"project": "billing", "change": "state-transition"}, original),
        ({"project": "orders"}, original),
        ({}, original),
    ]:
        results = memory.search(trigger, domain="product", scope=context)
        assert [result.id for result in results] == [expected]
    assert memory.search(trigger, domain="other", scope=scope) == []

    record = memory.get(revised)
    assert record.supersedes == original
    assert record.scope == scope
    assert (record.trigger, record.domain, record.metadata) == (
        trigger, "product", {"ticket": "PRD-12"},
    )
    assert memory.get(original).judgment == "Review the new transitions"


def test_narrower_and_same_scope_revisions_form_an_auditable_chain(memory):
    project = {"project": "orders"}
    original = memory.store("refund", "old", "old reason", scope=project)
    staging = memory.revise(
        original, judgment="staging", reasoning="staging reason",
        scope={"environment": "staging"},
    )
    latest = memory.revise(staging, judgment="latest", reasoning="follow-up")

    active_scope = {**project, "environment": "staging"}
    assert memory.get(latest).supersedes == staging
    assert memory.get(staging).supersedes == original
    assert memory.get(latest).scope == active_scope
    assert [r.id for r in memory.search("refund", scope=active_scope)] == [latest]
    assert [r.id for r in memory.search("refund", scope=project)] == [original]
    assert memory.search("refund", scope={"environment": "staging"}) == []
    assert memory.search("refund") == []


def test_mutually_exclusive_revisions_can_coexist(memory):
    original = memory.store("prices", "old", "old reason")
    for project in ("orders", "billing"):
        memory.revise(
            original, judgment=project, reasoning="local rule", scope={"project": project},
        )
    for project in ("orders", "billing"):
        results = memory.search("prices", scope={"project": project})
        assert [r.judgment for r in results] == [project]
    assert [r.id for r in memory.search("prices", scope={"project": "other"})] == [original]


def test_overlapping_sibling_or_conflicting_parent_scope_is_rejected_atomically(memory):
    original = memory.store("refund", "old", "old reason", scope={"project": "orders"})
    memory.revise(
        original, judgment="stage", reasoning="stage rule", scope={"environment": "staging"},
    )
    for conflicting in ({"region": "us"}, {"environment": "staging"}, {"project": "billing"}):
        with pytest.raises(ValueError):
            memory.revise(original, judgment="conflict", reasoning="conflict", scope=conflicting)
    with pytest.raises(KeyError):
        memory.revise("mem_missing", judgment="unlinked", reasoning="unlinked")
    assert memory.count() == 2


def test_similarity_threshold_or_previous_adoptions_cannot_revive_a_replaced_record(memory):
    original = memory.store("reconcile", "reconcile", "reconcile")
    for _ in range(10):
        memory.verify(original, adopted=True)
    revised = memory.revise(
        original, judgment="archive the ledger", reasoning="retain an audit history",
        scope={"project": "ledger"},
    )

    assert memory.search("reconcile", min_score=0.99, top_k=1)[0].id == original
    context = {"project": "ledger"}
    assert memory.search("reconcile", min_score=0.99, top_k=1, scope=context) == []
    assert memory.search("reconcile", use_utility=True, top_k=1, scope=context)[0].id == revised


def test_export_applies_scope_before_the_utility_threshold(memory):
    project = {"project": "orders"}
    original = memory.store("refund", "old", "old reason")
    memory.verify(original, adopted=True)
    revised = memory.revise(original, judgment="new", reasoning="new reason", scope=project)

    assert memory.export_triples(scope=project) == []
    memory.verify(revised, adopted=True)
    triples = memory.export_triples(scope=project)
    assert [(t.judgment, t.scope) for t in triples] == [("new", project)]
    assert [t.judgment for t in memory.export_triples()] == ["old"]


def test_v02_sqlite_record_can_be_revised_and_reopened(tmp_db_path, fake_embedder_cls):
    # Deliberately use v0.2's table layout without invoking the current schema builder.
    embedding = fake_embedder_cls().embed("refund").tobytes()
    with closing(sqlite3.connect(tmp_db_path)) as conn, conn:
        conn.execute(
            """CREATE TABLE memories (
                id TEXT PRIMARY KEY, trigger TEXT NOT NULL, judgment TEXT NOT NULL,
                reasoning TEXT NOT NULL, domain TEXT, metadata TEXT DEFAULT '{}',
                embedding BLOB NOT NULL, created_at REAL NOT NULL,
                utility_score REAL DEFAULT 0.0, adoption_count INTEGER DEFAULT 0,
                correction_count INTEGER DEFAULT 0)"""
        )
        conn.execute(
            """CREATE TABLE verification_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL REFERENCES memories(id),
                adopted INTEGER NOT NULL, user_correction TEXT, created_at REAL NOT NULL)"""
        )
        conn.execute(
            """INSERT INTO memories (id, trigger, judgment, reasoning, embedding,
                created_at, correction_count) VALUES ('old', 'refund', 'old', 'reason', ?, 1, 1)""",
            (embedding,),
        )
        conn.execute(
            """INSERT INTO verification_events (memory_id, adopted, user_correction, created_at)
                VALUES ('old', 0, 'Missing the refund window', 2)"""
        )
    project = {"project": "orders"}
    with EpisodicMemory(embedder=fake_embedder_cls(), db_path=tmp_db_path) as memory:
        old = memory.get("old")
        assert old.scope == {}
        assert old.supersedes is None
        assert old.correction_count == 1
        assert memory.search("refund")[0].id == "old"
        revised = memory.revise("old", judgment="new", reasoning="feedback", scope=project)
    with EpisodicMemory(embedder=fake_embedder_cls(), db_path=tmp_db_path) as reopened:
        assert reopened.get(revised).supersedes == "old"
        assert [r.id for r in reopened.search("refund", scope=project)] == [revised]
        assert [r.id for r in reopened.search("refund")] == ["old"]
        assert reopened.get("old").correction_count == 1
    with closing(sqlite3.connect(tmp_db_path)) as conn:
        assert conn.execute(
            "SELECT adopted, user_correction FROM verification_events WHERE memory_id = 'old'"
        ).fetchall() == [(0, "Missing the refund window")]


def test_concurrent_revisions_cannot_create_ambiguous_siblings(tmp_db_path, fake_embedder_cls):
    scope = {"project": "orders"}
    with EpisodicMemory(embedder=fake_embedder_cls(), db_path=tmp_db_path) as memory:
        original = memory.store("refund", "old", "reason")

    barrier = Barrier(2, timeout=10)

    def revise(judgment):
        with EpisodicMemory(embedder=fake_embedder_cls(), db_path=tmp_db_path) as writer:
            barrier.wait()
            try:
                return writer.revise(original, judgment=judgment, reasoning="feedback", scope=scope)
            except ValueError:
                return None

    with ThreadPoolExecutor(max_workers=2) as writers:
        accepted = [revision for revision in writers.map(revise, ("first", "second")) if revision]
    assert len(accepted) == 1
    with EpisodicMemory(embedder=fake_embedder_cls(), db_path=tmp_db_path) as reopened:
        assert reopened.count() == 2
        assert [r.id for r in reopened.search("refund", scope=scope)] == accepted


@pytest.mark.parametrize("bad_scope", ["orders", {"   ": "orders"}, {"project": 42}])
def test_malformed_scope_does_not_create_or_match_any_record(memory, bad_scope):
    original = memory.store("refund", "old", "old reason")
    with pytest.raises(ValueError):
        memory.store("refund", "new", "reason", scope=bad_scope)
    with pytest.raises(ValueError):
        memory.revise(original, judgment="new", reasoning="reason", scope=bad_scope)
    with pytest.raises(ValueError):
        memory.search("refund", scope=bad_scope)
    with pytest.raises(ValueError):
        memory.export_triples(scope=bad_scope)
    assert memory.count() == 1
