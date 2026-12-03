<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/fk965/episodic-memory/main/docs/logo-dark.svg">
    <img alt="Episodic Memory" src="https://raw.githubusercontent.com/fk965/episodic-memory/main/docs/logo-light.svg" width="60%">
  </picture>
</p>

<h3 align="center">
Recall past judgments and apply corrections where their conditions hold.
</h3>

<p align="center">
  <a href="https://pypi.org/project/episodic-judgment/"><img src="https://img.shields.io/pypi/v/episodic-judgment" alt="PyPI"></a>
  <a href="https://github.com/fk965/episodic-memory/blob/main/LICENSE"><img src="https://img.shields.io/github/license/fk965/episodic-memory" alt="License"></a>
  <a href="https://github.com/fk965/episodic-memory/actions"><img src="https://img.shields.io/github/actions/workflow/status/fk965/episodic-memory/test.yml" alt="CI"></a>
  <a href="https://codecov.io/gh/fk965/episodic-memory"><img src="https://img.shields.io/codecov/c/github/fk965/episodic-memory" alt="Coverage"></a>
  <a href="https://github.com/fk965/episodic-memory"><img src="https://img.shields.io/github/stars/fk965/episodic-memory" alt="Stars"></a>
	  <a href="https://dev.to/fk965/ai-agents-remember-facts-but-cant-learn-from-mistakes-heres-a-fix-tags-ai-agents-2ml9"><img src="https://img.shields.io/badge/blog-dev.to-8B5CF6" alt="Blog"></a>
</p>

---

## Why?

Most memory systems for AI agents store **facts**: "user prefers Python", "the API key is at X", "the last conversation was about Y".

They are **semantic memories** — they know *what* is true.

But agents don't just need to know things. They need to **judge** things:

- "Should I modify this config file directly, or ask the user first?"
- "The last time I changed database credentials, it broke the connection — try a different approach."
- "I've been burned by skipping tests in CI before. Never again."

These are **episodic memories**: decisions made, reasoning used, outcomes observed. They capture *how* the agent should behave, not just *what* is true.

**Episodic Memory** is a lightweight Python library that adds this missing dimension to your agent stack.

---

## How is this different?

| | Semantic Memory (Mem0, RAG, vector stores) | Episodic Memory (this) |
|---|---|---|
| **What it stores** | Facts, preferences, conversation history | Decisions, judgments, reasoning chains |
| **Query pattern** | "What does the user prefer?" | "How should I handle this situation?" |
| **Feedback loop** | Optimized for storing/updating facts | Separate adoption feedback, explicit revisions and observed results |
| **Ranking** | Primarily semantic similarity | Scope and revision eligibility first, then similarity with optional feedback weighting |
| **Optimized for** | Recalling what's relevant now | Surfacing what has held up over repeated use |
| **Training data output** | Not designed for this | Export (context, judgment, outcome) triples for fine-tuning |

**The key insight:** semantic memory answers "what is relevant?" Episodic memory adds "what has held up when we acted on it before?"

---

## Does the flywheel help? (Benchmark)

The v0.2 adoption-ranking benchmark uses a synthetic judgment-recall task: 10 scenarios, each with two competing judgments that look alike to an embedder — one correct, one plausible-but-wrong. A held-out query restates the scenario, and we measure how often the **correct** judgment ranks first.

The honest starting point is the **cosine baseline**: a plain embedder picks the correct judgment only a minority of the time, because it can't tell "looks relevant" from "is actually correct." That gap is the whole reason this library exists.

The real question is not "can utility feedback close that gap under perfect labels" (trivially yes — if you already know which judgment is correct, ranking by that label wins by construction). It's whether the flywheel still helps when the feedback signal is **noisy**, since real adoption/correction signals always are. So the benchmark runs three regimes:

- **Perfect signal** — a ceiling, not a real-world claim.
- **Noisy signal (20% flipped)** — a realistic feedback source.
- **Noisy signal (30% flipped)** — a pessimistic one.

Run it yourself (downloads the Sentence-BERT weights on first run):

```bash
pip install episodic-judgment sentence-transformers
python benchmarks/judgment_recall.py
```

> **This is a synthetic proof-of-concept, not production validation.** The scenarios are hand-written and the "correct" labels are ours. Real-world results depend entirely on your domain, embedding quality, and — most of all — how reliable your verification signal is. Treat the script as a starting point to adapt to your own data, not as evidence the technique will work for you.

---

## Quickstart

To use the v0.3 API from this checkout, run `python -m pip install .`. The default embedder downloads its model on first use. Pass an object with an `embed(text)` method returning a normalized NumPy vector to use your own model.

```python
from episodic_memory import EpisodicMemory

query = "What should I check in the order review?"
orders = {"project": "orders", "change": "status-transition"}

with EpisodicMemory() as memory:
    original = memory.store(
        trigger="Review an order requirement",
        judgment="Check the acceptance criteria for the proposed change.",
        reasoning="The reviewer needs to know what counts as done.",
        domain="product",
    )
    corrected = memory.revise(
        original,
        judgment="Also check how the new statuses apply to orders already in progress.",
        reasoning="The previous change missed existing orders and had to be reworked.",
        scope=orders,
    )

    assert memory.search(query, scope=orders)[0].id == corrected
    assert memory.search(query, scope={"project": "orders", "change": "copy"})[0].id == original
    assert memory.get(corrected).supersedes == original

    memory.verify(corrected, adopted=True)  # The reviewer followed the advice.
    # Later, when the result is known, attribute it to this exact version.
    memory.record_outcome(corrected, succeeded=True, source="migration acceptance test")
    assert memory.get_outcomes(corrected)[0].source == "migration acceptance test"
```

## How recall works

1. Supply the conditions you know at query time, such as project and environment. A memory matches when every key/value pair in its scope is present and equal. An omitted or empty query scope matches global memories only.
2. A matching revision replaces its parent for this query. This applies through a chain of revisions and happens before the similarity threshold or result limit. If the replacement falls below the threshold, that lineage yields no result. The original is still readable by ID.
3. Rank the eligible judgments. The default uses cosine similarity. `use_utility=True` preserves v0.2 adoption-based ranking. `rank_by_outcome=True` instead uses observed successes and failures. At the same positive similarity, favorable evidence lifts a judgment, missing evidence leaves its rank unchanged, and unfavorable evidence lowers it. Choose one weighting mode per query.

## When to use it

| Scenario | Without Episodic Memory | With Episodic Memory |
|---|---|---|
| Agent repeatedly makes the same mistake | Each run starts from scratch | Past judgment is retrieved — "last time this broke" |
| Agent needs to know your operation style | Hardcoded in system prompt, never evolves | Utility feedback loop reinforces what works |
| Onboarding new agents | Every agent needs its own instructions | A shared judgment store they can read from (see the concurrency note below) |
| Debugging agent behavior | "Why did it do that?" is guesswork | Every judgment carries its reasoning chain |

---

## API Reference

### `EpisodicMemory(embedder=None, db_path=":memory:")`

Create a memory store. Defaults to in-memory SQLite; pass `db_path` for persistence.

| Parameter | Default | Description |
|---|---|---|
| `embedder` | `None` (auto: SentenceTransformer) | Object implementing `embed(text)` with a normalized NumPy vector |
| `db_path` | `":memory:"` | Path to SQLite database file |

### `store(trigger, judgment, reasoning, domain=None, metadata=None, *, scope=None) → str`

Save a judgment and return its ID. A scope is a dictionary of exact, non-blank string keys and values. Extra query keys are allowed. Metadata is descriptive and does not participate in scope matching. Memories with no scope are global.

### `revise(memory_id, *, judgment, reasoning, scope=None) → str`

Create a new version. It inherits the trigger, domain, metadata and required conditions. Supply additional conditions to narrow its applicability, or omit them to replace the parent throughout the parent's scope. Each version starts with its own feedback history. Use `get(id)` to read any version, including its `scope` and `supersedes`.

Two direct revisions of one parent must be mutually exclusive. For example, project A and project B can have separate corrections. To refine project A for staging, revise the project A version. An inherited condition cannot be changed. Once a parent has scoped revisions, a new global replacement of that parent would overlap them and is rejected. Conflicting revisions raise `ValueError` and leave the database unchanged. An unknown parent raises `KeyError`.

### `search(query, top_k=5, domain=None, min_score=0.0, use_utility=False, utility_weight=0.5, *, scope=None, rank_by_outcome=False) → list[SearchResult]`

`domain` is an optional tag filter. `min_score` always applies to raw cosine similarity. Each result includes its ID, judgment, reasoning, trigger, domain, metadata, raw cosine distance, adoption-based utility score, scope and parent ID.

`utility_weight` sets the strength of the selected signal. Adoption weighting uses the Wilson lower bound on the adoption proportion. Outcome weighting adjusts similarity by `abs(similarity) × utility_weight × (successes − failures) / (successes + failures + z²)`, with the same default `z = 1.44` as adoption scoring.

### `verify(memory_id, adopted, user_correction=None)`

Record whether the agent followed the judgment and optionally save the user's feedback text. Call `revise` when you have an explicit replacement and know where it applies.

### `record_outcome(memory_id, *, succeeded, source)` and `get_outcomes(memory_id)`

Append an observed success or failure with a non-blank source, such as a test run or follow-up review. Each call records one observation. Leave unknown results unrecorded. Reading the history returns observations in insertion order, each with its result, source and timestamp. Adoption feedback, including data from v0.2, does not create outcome observations.

### `export_triples(min_utility=0.0, *, scope=None) → list[Triple]`

Export eligible judgments in the supplied context whose adoption-based utility exceeds the threshold. Each triple carries the record's required scope and the v0.2 adoption/correction counters in its `outcome` field. The export is a snapshot for that context. Keep the SQLite database to preserve revision links, exceptions in other contexts and individual outcome observations.

### `close()`

Close the underlying storage connection. Also works as a context manager: `with EpisodicMemory() as m: ...`

---

## The hard part is the verification signal

The caller supplies the scope, the corrected judgment and the evidence source. A reviewer's decision to follow advice is observable immediately. Whether that advice helped may only become clear after an acceptance test, an incident review or a later correction. Log each signal when it becomes available. The library does not infer scope from the query or verify the source on your behalf.

---

## When NOT to use it

- **If your agent only needs facts and preferences** — use Mem0 or a vector store. This library is not designed for semantic memory.
- **If you have no reliable way to verify judgments** — see the section above. Without a real feedback signal the utility scores stay flat and this degrades to a plain vector store.
- **For concurrent multi-process access** — the store wraps a single SQLite connection and is not built for many agents writing at once. It's safe for one process (or read-mostly sharing); heavy concurrent writes need a real database behind the `Storage` interface.
- **For more than ~10K records** — the current `knn_search` scans all rows in Python. At scale, swap in an ANN backend (e.g. `sqlite-vec` or `pgvector`) behind the `Storage` interface.

---

## Project Status

v0.3 adds scoped revisions and outcome-aware recall. Opening a v0.2 SQLite file adds tables for the new features. Existing judgments are global and retain their IDs, embeddings and adoption feedback. Upgrade all readers of a shared database before writing scoped records; v0.2 readers cannot enforce scope.

The tests exercise paired in-scope and out-of-scope examples. Measuring repeated corrections and misapplication on held-out, real project reviews remains open.

---

## Related Work

- **Mem0** (⭐58k) — Universal semantic memory layer for AI agents. Complementary: use Mem0 for facts, episodic-memory for judgments.
- **LangGraph** (⭐35k) — Stateful agent orchestration. Integrates via its `MemorySaver` interface.

---

## License

MIT — see [LICENSE](LICENSE).

---

## Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

Questions, ideas, or bugs? Open an [issue](https://github.com/fk965/episodic-memory/issues).

---

<p align="center">
  ⭐ If this project resonates, star it on GitHub — it helps others find it.
</p>
