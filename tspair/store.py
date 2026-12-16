"""Paths, configs and the per-stage JSONL store.

``StageStore``: ``<run>/<stage>/<dataset>.jsonl``, one JSON object per post, keyed by ``post_id``,
append-only, so a stopped run resumes and a crash loses at most the line being written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import yaml

PKG_DIR = Path(__file__).resolve().parent
REPO = PKG_DIR.parent                     # the geoalign repo root
CONFIG_DIR = PKG_DIR / "config"
OUTPUTS_DIR = PKG_DIR / "outputs"
REGISTRY_DIR = PKG_DIR / "registry"
DATA_DIR = REPO / "dataset" / "pilots"     # not in git (.gitignore: dataset/); copy by hand


def load_config(name: str) -> dict:
    with open(CONFIG_DIR / name) as fh:
        return yaml.safe_load(fh)


def run_root(run: str) -> Path:
    p = OUTPUTS_DIR / "runs" / run
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_dict(obj) -> dict:
    from dataclasses import asdict, is_dataclass
    return asdict(obj) if is_dataclass(obj) else dict(obj)


class StageStore:
    def __init__(self, stage: str, root: Path):
        self.stage = stage
        self.dir = Path(root) / stage

    def path(self, dataset: str) -> Path:
        return self.dir / f"{dataset}.jsonl"

    def read(self, dataset: str) -> list[dict]:
        path = self.path(dataset)
        if not path.exists():
            return []
        lines = path.read_text().splitlines()
        out = []
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if i == len(lines) - 1:      # truncated last line from a crash
                    break
                raise
        return out

    def read_map(self, dataset: str) -> dict[str, dict]:
        """post_id -> record (last write wins)."""
        return {str(r["post_id"]): r for r in self.read(dataset)}

    def done_ids(self, dataset: str) -> set[str]:
        return {str(r["post_id"]) for r in self.read(dataset)}

    def append(self, dataset: str, records: Iterable) -> int:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path(dataset)
        self._repair_tail(path)
        n = 0
        with open(path, "a") as fh:
            for rec in records:
                d = to_dict(rec)
                if "post_id" not in d:
                    raise ValueError("record without post_id")
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
                fh.flush()
                n += 1
        return n

    def pending(self, posts: list) -> list:
        done = {d: self.done_ids(d) for d in {p.dataset for p in posts}}
        return [p for p in posts if p.post_id not in done[p.dataset]]

    @staticmethod
    def _repair_tail(path: Path) -> None:
        if not path.exists() or path.stat().st_size == 0:
            return
        text = path.read_text()
        if text.endswith("\n"):
            return
        path.write_text(text[: text.rfind("\n") + 1] if "\n" in text else "")
