"""Data in and out (the ``io`` module of the design; renamed so it never shadows the stdlib).

- ``load_tweets``: the corpus JSONL files of the included events, as ``Tweet`` records.
- ``StageStore``: one JSONL file per (stage, event), keyed by ``tweet_id``, append-only so a crash
  loses at most the line being written; ``pending`` lists the tweets a stage has not done yet.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import yaml

from .records import Tweet, to_dict

PKG_DIR = Path(__file__).resolve().parent
CORPUS_DIR = PKG_DIR / "dataset/humAID"     # <event>/{train,dev}.jsonl (HumAID English tweets used by CrisisTS)
CONFIG_DIR = PKG_DIR / "config"
OUTPUTS_DIR = PKG_DIR / "outputs"
CORPUS_FILES = ("train", "dev")


def load_config(name: str) -> dict:
    with open(CONFIG_DIR / name) as fh:
        return yaml.safe_load(fh)


def event_profiles() -> dict:
    return load_config("event_profiles.yaml")["events"]


def included_events() -> list[str]:
    return sorted(e for e, p in event_profiles().items() if p.get("include"))


def run_root(run: str, outputs_dir: Path = OUTPUTS_DIR) -> Path:
    """Folder of one run: ``outputs/runs/<run>/``. Stage stores of a run live under it."""
    if not run or "/" in run or run.startswith("."):
        raise ValueError(f"bad run name {run!r}")
    return Path(outputs_dir) / "runs" / run


def require_profile_fields(events: Iterable[str], fields: Iterable[str], profiles: dict | None = None) -> None:
    """Raise one clear error listing every (event, field) that is still null in event_profiles.yaml."""
    profiles = profiles if profiles is not None else event_profiles()
    missing = [f"{e}.{f}" for e in events for f in fields if profiles[e].get(f) in (None, [], "")]
    if missing:
        raise ValueError("event_profiles.yaml fields not filled: " + ", ".join(missing))


def load_tweets(events: Iterable[str] | None = None, corpus_dir: Path = CORPUS_DIR) -> list[Tweet]:
    """Load tweets of ``events`` (default: included events), in a fixed order. Duplicate IDs raise."""
    profiles = event_profiles()
    events = included_events() if events is None else list(events)
    tweets, seen = [], set()
    for event in events:
        hazard = profiles[event]["hazard"]
        for split in CORPUS_FILES:
            path = Path(corpus_dir) / event / f"{split}.jsonl"
            if not path.exists():
                continue
            with open(path) as fh:
                for line in fh:
                    r = json.loads(line)
                    tid = str(r["tweet_id"])
                    if tid in seen:
                        raise ValueError(f"duplicate tweet_id {tid} in {path}")
                    seen.add(tid)
                    tweets.append(Tweet(
                        tweet_id=tid, event=event, hazard=hazard, text=r["text"],
                        created_at=r["created_at"], user_id=str(r["user_id"]),
                        humaid_class=r["humAID_class"],
                        location_mentions=r.get("location_mentions") or [],
                        corpus_split=split,
                    ))
    return tweets


class StageStore:
    """Outputs of one stage: ``<root>/<stage>/<event>.jsonl``, one JSON object per tweet."""

    def __init__(self, stage: str, root: Path = OUTPUTS_DIR):
        self.stage = stage
        self.dir = Path(root) / stage

    def path(self, event: str) -> Path:
        return self.dir / f"{event}.jsonl"

    def read(self, event: str) -> list[dict]:
        """All records of ``event``. A truncated last line (crash mid-write) is skipped."""
        path = self.path(event)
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
                if i == len(lines) - 1:
                    break
                raise
        return out

    def done_ids(self, event: str) -> set[str]:
        return {str(r["tweet_id"]) for r in self.read(event)}

    def append(self, event: str, records: Iterable) -> int:
        """Append records (dicts or dataclasses with ``tweet_id``). Returns the number written."""
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self.path(event)
        self._repair_tail(path)
        n = 0
        with open(path, "a") as fh:
            for rec in records:
                d = rec if isinstance(rec, dict) else to_dict(rec)
                if "tweet_id" not in d:
                    raise ValueError("record without tweet_id")
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
                fh.flush()
                n += 1
        return n

    def pending(self, tweets: list[Tweet]) -> list[Tweet]:
        """Tweets this stage has not written yet."""
        done = {e: self.done_ids(e) for e in {t.event for t in tweets}}
        return [t for t in tweets if t.tweet_id not in done[t.event]]

    def read_all(self, events: Iterable[str]) -> dict[str, dict]:
        """``tweet_id -> record`` over several events (last write wins)."""
        return {str(r["tweet_id"]): r for e in events for r in self.read(e)}

    @staticmethod
    def _repair_tail(path: Path) -> None:
        """Drop a truncated last line left by a crash, so appends start on a clean line."""
        if not path.exists() or path.stat().st_size == 0:
            return
        text = path.read_text()
        if text.endswith("\n"):
            return
        keep = text[: text.rfind("\n") + 1] if "\n" in text else ""
        path.write_text(keep)
