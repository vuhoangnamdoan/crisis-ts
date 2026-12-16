"""Run context: run folder, cache, LLM client, stores."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .cache import Cache
from .store import StageStore, run_root

ORDER = ["anchors", "resolve", "select", "retrieve", "align", "audit"]


@dataclass
class Ctx:
    run: str
    llm: object = None                 # tspair.llm.LLM, or None for stages without model calls
    cache: Cache = None
    root: Path = field(init=False)

    def __post_init__(self):
        self.root = run_root(self.run)
        if self.cache is None:
            self.cache = Cache()              # shared across runs: outputs/cache.sqlite

    def store(self, stage: str) -> StageStore:
        return StageStore(stage, self.root)
