"""Episodic Memory — public API surface.

Usage::

    from episodic_memory import EpisodicMemory
"""

from .core import EpisodicMemory
from .outcomes import OutcomeRecord
from .types import MemoryRecord, SearchResult, Triple

__all__ = [
    "EpisodicMemory",
    "MemoryRecord",
    "OutcomeRecord",
    "SearchResult",
    "Triple",
]

__version__ = "0.3.0"
