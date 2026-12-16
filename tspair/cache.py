"""Cache and audit log (SQLite).

Two tables:
- ``llm_calls``: one row per (stage, model, options, rendered prompt). Stores the input, the raw output,
  the parsed JSON, whether it passed the schema, attempts, tokens, seconds and the thinking text (when
  thinking is on). A rerun with the same
  inputs is served from here, so the build is repeatable.
- ``tool_calls``: one row per (tool, input) for non-LLM tools (gazetteer, OpenStreetMap, GEE weather).

Key = sha256 of the canonical JSON of the key parts (sorted keys, no whitespace).
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

from .store import OUTPUTS_DIR

DEFAULT_PATH = OUTPUTS_DIR / "cache.sqlite"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_calls (
    key TEXT PRIMARY KEY,
    stage TEXT NOT NULL,
    model TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    raw_output TEXT,
    parsed_json TEXT,
    valid INTEGER NOT NULL,
    error TEXT,
    attempts INTEGER NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    seconds REAL,
    created_at REAL NOT NULL,
    reasoning TEXT
);
CREATE INDEX IF NOT EXISTS llm_stage_model ON llm_calls (stage, model);
CREATE TABLE IF NOT EXISTS tool_calls (
    key TEXT PRIMARY KEY,
    tool TEXT NOT NULL,
    input_json TEXT NOT NULL,
    output_json TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def llm_key(stage: str, model: str, options: dict, messages: list[dict]) -> str:
    return sha256(canonical({"stage": stage, "model": model, "options": options, "messages": messages}))


def tool_key(tool: str, payload: dict) -> str:
    return sha256(canonical({"tool": tool, "payload": payload}))


class Cache:
    def __init__(self, path: Path | str = DEFAULT_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        cols = {r[1] for r in self._db.execute("PRAGMA table_info(llm_calls)")}
        if "reasoning" not in cols:                      # cache made before thinking was stored
            self._db.execute("ALTER TABLE llm_calls ADD COLUMN reasoning TEXT")
        self._db.commit()

    # ---- LLM calls -------------------------------------------------------------------------
    def get_llm(self, key: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM llm_calls WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["parsed"] = json.loads(d.pop("parsed_json")) if d["parsed_json"] is not None else None
        d["valid"] = bool(d["valid"])
        return d

    def put_llm(self, key: str, *, stage: str, model: str, payload: dict,
                raw_output: str | None, parsed, valid: bool, error: str | None,
                attempts: int, prompt_tokens: int | None, completion_tokens: int | None,
                seconds: float | None, reasoning: str | None = None) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO llm_calls VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (key, stage, model, canonical(payload), raw_output,
                 None if parsed is None else canonical(parsed), int(valid), error, attempts,
                 prompt_tokens, completion_tokens, seconds, time.time(), reasoning))
            self._db.commit()

    def llm_outputs(self) -> list[tuple[str, str, str | None, str | None]]:
        """(stage, tweet, raw model output, thinking text) of every cached call, oldest first."""
        with self._lock:
            rows = self._db.execute("SELECT stage, payload_json, raw_output, reasoning FROM llm_calls "
                                    "ORDER BY created_at").fetchall()
        return [(r[0], json.loads(r[1]).get("tweet", ""), r[2], r[3]) for r in rows]

    def llm_stats(self, stage: str | None = None) -> list[dict]:
        """Calls, invalid-JSON rate and mean seconds per (stage, model)."""
        sql = ("SELECT stage, model, COUNT(*) AS calls, "
               "AVG(1 - valid) AS invalid_rate, AVG(seconds) AS mean_seconds, "
               "AVG(prompt_tokens) AS mean_prompt_tokens, AVG(completion_tokens) AS mean_completion_tokens "
               "FROM llm_calls {} GROUP BY stage, model")
        args: tuple = ()
        if stage:
            sql, args = sql.format("WHERE stage = ?"), (stage,)
        else:
            sql = sql.format("")
        with self._lock:
            return [dict(r) for r in self._db.execute(sql, args).fetchall()]

    # ---- tool calls ------------------------------------------------------------------------
    def get_tool(self, tool: str, payload: dict):
        with self._lock:
            row = self._db.execute("SELECT output_json FROM tool_calls WHERE key = ?",
                                   (tool_key(tool, payload),)).fetchone()
        return None if row is None else json.loads(row[0])

    def put_tool(self, tool: str, payload: dict, output) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO tool_calls VALUES (?,?,?,?,?)",
                             (tool_key(tool, payload), tool, canonical(payload), canonical(output),
                              time.time()))
            self._db.commit()

    def cached_tool(self, tool: str, payload: dict, fn):
        """Return the cached output of ``tool`` for ``payload``, or run ``fn()`` and store it."""
        hit = self.get_tool(tool, payload)
        if hit is not None:
            return hit
        out = fn()
        self.put_tool(tool, payload, out)
        return out

    def close(self) -> None:
        with self._lock:
            self._db.close()
