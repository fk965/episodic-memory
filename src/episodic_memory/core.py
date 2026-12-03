"""Episodic Memory — a memory layer that remembers how your agent decided."""

from __future__ import annotations

from typing import Any

from . import embed as embed_module
from .embed import SupportsEmbed
from .outcomes import OutcomeRecord
from .storage import Storage, validate_scope
from .types import MemoryRecord, SearchResult, Triple


class EpisodicMemory:
    """In-process episodic memory store for agent judgments.

    Usage::

        memory = EpisodicMemory()
        mem_id = memory.store(
            trigger="User asks to modify config.json",
            judgment="Production config changes must be confirmed first",
            reasoning="Direct config writes have caused outages before.",
            domain="ops",
        )
        results = memory.search("Can I edit production config?")
        memory.verify(mem_id, adopted=True)
    """

    def __init__(
        self,
        embedder: SupportsEmbed | None = None,
        db_path: str = ":memory:",
    ):
        self._storage = Storage(db_path=db_path)
        self._embedder: SupportsEmbed = embedder or embed_module.Embedder()

    # ── Public API ──────────────────────────────────────────────

    def store(
        self,
        trigger: str,
        judgment: str,
        reasoning: str,
        domain: str | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        scope: dict[str, str] | None = None,
    ) -> str:
        """Store a new episodic memory.

        Args:
            trigger: What situation prompted this judgment.
            judgment: The judgment or decision itself.
            reasoning: Why this judgment was made.
            domain: Optional domain tag (e.g. "ops", "coding", "security").
            metadata: Optional dict of arbitrary metadata.
            scope: Exact key/value conditions required for recall.

        Returns:
            Memory ID string (e.g. "mem_abc123").
        """
        return self._store(trigger, judgment, reasoning, domain, metadata, validate_scope(scope))

    def _store(
        self,
        trigger: str,
        judgment: str,
        reasoning: str,
        domain: str | None,
        metadata: dict[str, Any] | None,
        scope: dict[str, str],
        supersedes: str | None = None,
    ) -> str:
        if not trigger or not judgment or not reasoning:
            raise ValueError("trigger, judgment, and reasoning must be non-empty")
        memory_id = self._storage.generate_id()
        text_to_embed = f"{trigger}\n{judgment}\n{reasoning}"
        vector = self._embedder.embed(text_to_embed)
        self._storage.insert(
            memory_id=memory_id,
            trigger=trigger,
            judgment=judgment,
            reasoning=reasoning,
            embedding=vector,
            domain=domain,
            metadata=metadata,
            scope=scope,
            supersedes=supersedes,
        )
        return memory_id

    def revise(
        self,
        memory_id: str,
        *,
        judgment: str,
        reasoning: str,
        scope: dict[str, str] | None = None,
    ) -> str:
        """Replace a judgment within its existing scope or a narrower one.

        Returns a new ID. The original remains available via get(). Sibling
        revisions must be mutually exclusive. To refine a revision, use its ID.
        """
        original = self.get(memory_id)
        if original is None:
            raise KeyError(f"No memory with id {memory_id!r}")
        conditions = original.scope | validate_scope(scope)
        if not original.scope.items() <= conditions.items():
            raise ValueError("A revision cannot change an inherited scope condition")
        return self._store(
            original.trigger, judgment, reasoning, original.domain, original.metadata,
            conditions, supersedes=memory_id,
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        domain: str | None = None,
        min_score: float = 0.0,
        use_utility: bool = False,
        utility_weight: float = 0.5,
        *,
        scope: dict[str, str] | None = None,
        rank_by_outcome: bool = False,
    ) -> list[SearchResult]:
        """Search past judgments by semantic similarity.

        Args:
            query: Natural language query.
            top_k: Maximum number of results.
            domain: Optional domain filter.
            min_score: Minimum similarity threshold (0.0 = no filter).
            use_utility: Weight similarity by adoption and correction feedback.
            utility_weight: Weight of the selected feedback signal.
            scope: Known conditions. Missing keys never match required conditions.
            rank_by_outcome: Weight similarity by observed successes and failures
                instead of adoption. With no observations the adjustment is zero.

        Returns:
            List of SearchResult, ordered by relevance descending.
        """
        if use_utility and rank_by_outcome:
            raise ValueError("Choose either use_utility or rank_by_outcome")
        query_scope = validate_scope(scope)
        query_vec = self._embedder.embed(query)
        results = self._storage.knn_search(
            query_vec,
            top_k=top_k,
            domain=domain,
            min_score=min_score,
            use_utility=use_utility,
            utility_weight=utility_weight,
            scope=query_scope,
            rank_by_outcome=rank_by_outcome,
        )
        return [
            SearchResult(
                id=r["id"],
                judgment=r["judgment"],
                reasoning=r["reasoning"],
                trigger=r["trigger"],
                domain=r["domain"],
                distance=r["distance"],
                metadata=r["metadata"],
                utility_score=r["utility_score"],
                scope=r["scope"],
                supersedes=r["supersedes"],
            )
            for r in results
        ]

    def verify(
        self,
        memory_id: str,
        adopted: bool,
        user_correction: str | None = None,
    ) -> None:
        """Record adoption feedback. A text correction is retained as feedback.

        Args:
            memory_id: ID returned by store().
            adopted: True if the agent followed this judgment.
            user_correction: User's correction if the judgment was wrong.
        """
        if self._storage.get(memory_id) is None:
            raise KeyError(f"No memory with id {memory_id!r}")
        self._storage.record_verification(memory_id, adopted, user_correction)

    def record_outcome(self, memory_id: str, *, succeeded: bool, source: str) -> None:
        """Log an observed result and its source for this exact judgment version."""
        self._storage.record_outcome(memory_id, succeeded=succeeded, source=source)

    def get_outcomes(self, memory_id: str) -> list[OutcomeRecord]:
        """Read observations for this version in the order they were recorded."""
        return self._storage.get_outcomes(memory_id)

    def get(self, memory_id: str) -> MemoryRecord | None:
        """Retrieve a single memory record by ID."""
        row = self._storage.get(memory_id)
        if row is None:
            return None
        return MemoryRecord(**row)

    def count(self) -> int:
        """Number of stored memories."""
        return self._storage.count()

    def close(self) -> None:
        """Close the underlying storage connection."""
        self._storage.close()

    def __enter__(self) -> "EpisodicMemory":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def export_triples(
        self,
        min_utility: float = 0.0,
        *,
        scope: dict[str, str] | None = None,
    ) -> list[Triple]:
        """Export (context, judgment, outcome) triples for fine-tuning.

        Only exports memories whose utility strictly exceeds the threshold,
        so unverified memories (utility 0.0) are excluded by default.
        """
        triples: list[Triple] = []
        for mem in self._storage.get_all(scope=scope):
            if mem["utility_score"] <= min_utility:
                continue
            triples.append(Triple(
                context=mem["trigger"],
                judgment=mem["judgment"],
                scope=mem["scope"],
                outcome={
                    "utility_score": mem["utility_score"],
                    "adoption_count": mem["adoption_count"],
                    "correction_count": mem["correction_count"],
                },
            ))
        return triples
