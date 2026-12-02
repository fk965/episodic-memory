"""Tests for observed outcomes as a feedback channel separate from adoption."""

from __future__ import annotations

import pytest

from episodic_memory import EpisodicMemory


def test_outcome_ranking_is_independent_of_adoption(memory):
    text = ("review transition", "check existing orders", "old orders may still be active")
    failed, unknown, succeeded = (memory.store(*text) for _ in range(3))
    for _ in range(5):
        memory.verify(failed, adopted=True)
    memory.record_outcome(failed, succeeded=False, source="reopened ticket")
    memory.record_outcome(succeeded, succeeded=True, source="acceptance test")

    ranked = memory.search("review transition", rank_by_outcome=True)
    assert [r.id for r in ranked] == [succeeded, unknown, failed]
    assert memory.search("review transition", use_utility=True)[0].id == failed
    assert memory.get(succeeded).adoption_count == 0
    assert memory.get(failed).correction_count == 0
    assert memory.get_outcomes(unknown) == []


def test_outcome_weight_uses_amount_of_evidence(memory):
    text = ("review transition", "check existing orders", "it affects existing orders")
    once, twice, mixed = (memory.store(*text) for _ in range(3))
    for mid in (once, twice, mixed):
        memory.record_outcome(mid, succeeded=True, source="review")
    memory.record_outcome(twice, succeeded=True, source="follow-up")
    memory.record_outcome(mixed, succeeded=False, source="regression")
    assert [r.id for r in memory.search("transition", rank_by_outcome=True)] == [
        twice, once, mixed,
    ]


def test_outcome_history_is_ordered_and_persistent(tmp_db_path, fake_embedder_cls):
    with EpisodicMemory(embedder=fake_embedder_cls(), db_path=tmp_db_path) as memory:
        mid = memory.store("trigger", "judgment", "reasoning")
        memory.record_outcome(mid, succeeded=True, source="test run 62")
        memory.record_outcome(mid, succeeded=False, source="follow-up review")

    with EpisodicMemory(embedder=fake_embedder_cls(), db_path=tmp_db_path) as reopened:
        outcomes = reopened.get_outcomes(mid)
        assert [(r.succeeded, r.source) for r in outcomes] == [
            (True, "test run 62"), (False, "follow-up review"),
        ]
        assert all(r.created_at > 0 for r in outcomes)


@pytest.mark.parametrize("source", ["", "   ", None])
def test_outcome_requires_source(memory, source):
    mid = memory.store("trigger", "judgment", "reasoning")
    with pytest.raises(ValueError):
        memory.record_outcome(mid, succeeded=True, source=source)
    assert not memory.get_outcomes(mid)


def test_invalid_observation_does_not_create_an_event(memory):
    with pytest.raises(KeyError):
        memory.record_outcome("missing", succeeded=True, source="review")
    mid = memory.store("trigger", "judgment", "reasoning")
    with pytest.raises(ValueError):
        memory.record_outcome(mid, succeeded="unknown", source="review")
    assert not memory.get_outcomes(mid)


def test_ranking_signals_are_mutually_exclusive(memory):
    with pytest.raises(ValueError):
        memory.search("review", use_utility=True, rank_by_outcome=True)
