"""LLM calls: prompt files, JSON schemas, and one cached call to the vLLM server.

Prompts: ``prompts/preamble.txt`` is the system message, ``prompts/<stage>.txt`` the task. Templates use
``$name`` fields filled with ``string.Template.substitute``: a missing field raises, so a prompt is never
sent with a blank. A literal dollar sign is written ``$$``.

Call: cache lookup -> model call (JSON schema enforced by vLLM) -> parse -> validate against the schema ->
one retry with the error message if invalid -> store in the cache. The cache key is
(stage, model, options, rendered messages), so editing a prompt or a setting simply makes new calls.

Thinking (models.yaml ``thinking``, per step): when on, Qwen reasons before it answers. vLLM must run with
``--reasoning-parser qwen3``: it then returns the thinking separately and applies the JSON schema only to
the answer. The thinking text is stored in the cache next to the answer.
"""

from __future__ import annotations

import copy
import json
import re
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from string import Template
from typing import Callable

import jsonschema
import requests

from .cache import Cache, llm_key
from .store import PKG_DIR, load_config

PROMPTS_DIR = PKG_DIR / "prompts"
SCHEMAS_DIR = PKG_DIR / "schemas"
PROGRESS_EVERY = 100        # print a progress line every N new model calls of a step
_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")

# A transport takes the request (model, stage, messages, schema, options) and returns
# (content, prompt_tokens, completion_tokens) or (content, prompt_tokens, completion_tokens, thinking text).
Transport = Callable[[dict], tuple]


# ---- prompts and schemas ---------------------------------------------------------------------
@lru_cache(maxsize=None)
def _read(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def render(stage: str, **fields) -> list[dict]:
    """Messages for one call: system preamble + filled task template."""
    system = _read(str(PROMPTS_DIR / "preamble.txt"))
    task = Template(_read(str(PROMPTS_DIR / f"{stage}.txt"))).substitute(**fields)
    return [{"role": "system", "content": system}, {"role": "user", "content": task}]


def schema(stage: str) -> dict:
    """A fresh copy of the stage's JSON schema (callers may edit it, e.g. set an enum)."""
    return copy.deepcopy(json.loads(_read(str(SCHEMAS_DIR / f"{stage}.json"))))


def parse_json(text: str):
    """Parse model output, tolerating a ```json fence around it."""
    return json.loads(_FENCE_RE.sub("", text.strip()))


# ---- transport -------------------------------------------------------------------------------
def _post_with_retry(url: str, body: dict, timeout_s: float, retries: int = 3) -> dict:
    """POST with retries on connection errors, connect timeouts and 5xx (backoff 2, 4, 8 s). A read timeout
    (the server is still writing the reply) is not resent: the same call would run as long again."""
    for attempt in range(retries + 1):
        try:
            r = requests.post(url, json=body, timeout=timeout_s)
            if r.status_code < 500:
                r.raise_for_status()
                return r.json()
            err: Exception = requests.HTTPError(f"{r.status_code}: {r.text[:200]}")
        except requests.ReadTimeout:
            raise
        except (requests.ConnectionError, requests.Timeout) as exc:
            err = exc
        if attempt == retries:
            raise err
        time.sleep(2 ** (attempt + 1))
    raise RuntimeError("unreachable")


def http_transport(base_url: str, timeout_s: float = 300, retries: int = 3) -> Transport:
    """OpenAI-compatible ``/chat/completions`` with ``response_format`` json_schema (vLLM)."""
    url = base_url.rstrip("/") + "/chat/completions"

    def send(req: dict):
        opts = dict(req["options"])
        thinking = bool(opts.pop("thinking"))
        body = {"model": req["model"], "messages": req["messages"], **opts,     # sampling settings
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": req["stage"], "schema": req["schema"], "strict": True}},
                "chat_template_kwargs": {"enable_thinking": thinking}}
        j = _post_with_retry(url, body, timeout_s, retries)
        usage = j.get("usage") or {}
        msg = j["choices"][0]["message"]
        reasoning = msg.get("reasoning") or msg.get("reasoning_content")     # field name differs by vLLM version
        return msg["content"], usage.get("prompt_tokens"), usage.get("completion_tokens"), reasoning
    return send


# ---- the call --------------------------------------------------------------------------------
@dataclass
class LLMResult:
    data: dict | None          # parsed, schema-valid JSON; None if invalid after retries
    valid: bool
    raw: str | None
    cached: bool
    attempts: int
    prompt_tokens: int | None
    completion_tokens: int | None
    seconds: float | None
    error: str | None
    model: str
    no_reply: bool = False     # the server gave no answer (timeout, connection): not cached, try again later


class LLM:
    def __init__(self, cache: Cache | None = None, config: dict | None = None,
                 transport: Transport | None = None):
        self.config = config or load_config("models.yaml")
        self.cache = cache or Cache()
        self.transport = transport or http_transport(self.config["base_url"], self.config.get("timeout_s", 300))
        self._warned_no_reasoning = False
        self._new_calls: dict[str, int] = {}             # model calls made in this run, per step
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()                   # calls may come from several threads

    def model_for(self, stage: str) -> str:
        return self.config["models"][stage]

    def options_for(self, stage: str) -> dict:
        """Sampling settings of a step: the thinking or no_thinking set of models.yaml, plus the switch."""
        thinking = bool(self.config["thinking"][stage])
        return {**self.config["sampling"]["thinking" if thinking else "no_thinking"], "thinking": thinking}

    def health_check(self, models: list[str]) -> None:
        """Fail fast if the server is down or does not serve one of ``models``."""
        base = self.config["base_url"].rstrip("/")
        try:
            r = requests.get(f"{base}/models", timeout=10)
            r.raise_for_status()
            served = {m["id"] for m in r.json().get("data", [])}
        except requests.RequestException as exc:
            raise RuntimeError(f"vLLM server not reachable at {base}: {exc}") from None
        missing = [m for m in models if m not in served]
        if missing:
            raise RuntimeError(f"vLLM does not serve {missing} (it serves {sorted(served)}). "
                               "Start it with: vllm serve <model>")

    def call(self, stage: str, payload: dict, messages: list[dict], schema: dict) -> LLMResult:
        """Run one stage call. ``payload`` is the input the prompt was rendered from (kept for the audit log)."""
        model = self.model_for(stage)
        options = self.options_for(stage)
        key = llm_key(stage, model, options, messages)
        hit = self.cache.get_llm(key)
        if hit is not None:
            return LLMResult(hit["parsed"], hit["valid"], hit["raw_output"], True, hit["attempts"],
                             hit["prompt_tokens"], hit["completion_tokens"], hit["seconds"], hit["error"], model)

        validator = jsonschema.Draft202012Validator(schema)
        max_attempts = 1 + int(self.config.get("max_retries", 1))
        msgs = list(messages)
        raw = parsed = error = reasoning = None
        p_tok = c_tok = 0
        t0 = time.perf_counter()
        attempts = 0
        for attempts in range(1, max_attempts + 1):
            try:
                raw, pt, ct, *rest = self.transport({"model": model, "stage": stage, "messages": msgs,
                                                     "schema": schema, "options": options})
            except requests.ConnectionError as exc:       # server down (after the transport's retries): stop
                raise RuntimeError(f"vLLM not reachable, run stopped (finished calls are saved): {exc}") from None
            except requests.RequestException as exc:      # read timeout, 5xx after retries: skip this tweet
                print(f"WARNING: no reply from vLLM for one {stage} call, skipped for this run: {exc}",
                      flush=True)
                return LLMResult(None, False, None, False, attempts, p_tok or None, c_tok or None,
                                 time.perf_counter() - t0, f"no reply: {exc}", model, no_reply=True)
            reasoning = rest[0] if rest else None
            if options["thinking"] and not reasoning and not self._warned_no_reasoning:
                self._warned_no_reasoning = True
                print(f"WARNING: thinking is on for {stage} but vLLM returned no thinking text. "
                      "Start vLLM with --reasoning-parser qwen3.")
            p_tok += pt or 0
            c_tok += ct or 0
            try:
                candidate = parse_json(raw)
                errors = sorted(validator.iter_errors(candidate), key=lambda e: list(e.path))
                if not errors:
                    parsed, error = candidate, None
                    break
                error = "; ".join(e.message for e in errors[:3])
            except json.JSONDecodeError as exc:
                error = f"invalid JSON: {exc}"
            msgs = list(messages) + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"Your answer did not match the schema ({error}). "
                                            "Return only JSON that matches the schema."},
            ]
        seconds = time.perf_counter() - t0
        valid = parsed is not None
        with self._lock:
            n = self._new_calls[stage] = self._new_calls.get(stage, 0) + 1
        if n % PROGRESS_EVERY == 0:
            print(f"  [{stage}] {n} model calls, {(time.perf_counter() - self._t0) / 3600:.1f} h since start",
                  flush=True)
        self.cache.put_llm(key, stage=stage, model=model, payload=payload, raw_output=raw, parsed=parsed,
                           valid=valid, error=error, attempts=attempts, prompt_tokens=p_tok or None,
                           completion_tokens=c_tok or None, seconds=seconds, reasoning=reasoning)
        return LLMResult(parsed, valid, raw, False, attempts, p_tok or None, c_tok or None, seconds, error, model)
