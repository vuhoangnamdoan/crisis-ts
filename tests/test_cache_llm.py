"""Cache and LLM wrapper, with a fake transport (no model needed)."""

import pytest

from geoalign import llm as llm_mod
from geoalign.cache import Cache, llm_key
from geoalign.llm import LLM, parse_json

SCHEMA = {"type": "object", "properties": {"chosen_id": {"type": ["string", "null"]}},
          "required": ["chosen_id"], "additionalProperties": False}
CONFIG = {"base_url": "http://h:8000/v1", "temperature": 0, "seed": 0, "thinking": False, "max_retries": 1,
          "models": {"resolver": "m1", "reader": "m2"}}
OPTS = {"temperature": 0, "seed": 0, "thinking": False}
MSGS = [{"role": "user", "content": "pick"}]
PAYLOAD = {"mention": "Florence", "candidates": ["1", "2"]}


class FakeTransport:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.requests = []

    def __call__(self, req):
        self.requests.append(req)
        return self.outputs.pop(0), 100, 10


@pytest.fixture
def cache(tmp_path):
    c = Cache(tmp_path / "c.sqlite")
    yield c
    c.close()


# ---- cache --------------------------------------------------------------------------------------
def test_key_depends_on_every_part():
    base = llm_key("resolver", "m1", OPTS, MSGS)
    assert base == llm_key("resolver", "m1", dict(reversed(list(OPTS.items()))), MSGS)    # order-free
    assert base != llm_key("resolver", "m2", OPTS, MSGS)
    assert base != llm_key("reader", "m1", OPTS, MSGS)
    assert base != llm_key("resolver", "m1", dict(OPTS, thinking=True), MSGS)
    assert base != llm_key("resolver", "m1", OPTS, [{"role": "user", "content": "pick, edited"}])


def test_tool_cache_runs_once(cache):
    calls = []
    fn = lambda: calls.append(1) or {"v": 1}
    assert cache.cached_tool("gazetteer", {"q": "a"}, fn) == {"v": 1}
    assert cache.cached_tool("gazetteer", {"q": "a"}, fn) == {"v": 1}
    assert len(calls) == 1


# ---- LLM wrapper ----------------------------------------------------------------------------------
def test_valid_first_try_then_replay(cache):
    t = FakeTransport(['{"chosen_id": "2"}'])
    llm = LLM(cache, CONFIG, t)
    r1 = llm.call("resolver", PAYLOAD, MSGS, SCHEMA)
    assert r1.valid and r1.data == {"chosen_id": "2"} and r1.attempts == 1 and not r1.cached
    r2 = llm.call("resolver", PAYLOAD, MSGS, SCHEMA)       # replay: no new transport call
    assert r2.cached and r2.data == r1.data and len(t.requests) == 1
    assert t.requests[0]["model"] == "m1" and t.requests[0]["options"] == OPTS


def test_invalid_then_valid_retries_once(cache):
    t = FakeTransport(['{"chosen": 2}', '{"chosen_id": null}'])
    r = LLM(cache, CONFIG, t).call("resolver", PAYLOAD, MSGS, SCHEMA)
    assert r.valid and r.data == {"chosen_id": None} and r.attempts == 2
    assert "did not match the schema" in t.requests[1]["messages"][-1]["content"]
    assert r.prompt_tokens == 200


def test_invalid_twice_is_stored_as_invalid(cache):
    t = FakeTransport(["not json", '{"chosen_id": 5}'])
    llm = LLM(cache, CONFIG, t)
    r = llm.call("resolver", PAYLOAD, MSGS, SCHEMA)
    assert not r.valid and r.data is None and r.attempts == 2 and r.error
    again = llm.call("resolver", PAYLOAD, MSGS, SCHEMA)    # cached, not re-asked
    assert again.cached and not again.valid and len(t.requests) == 2
    stats = cache.llm_stats("resolver")[0]
    assert stats["calls"] == 1 and stats["invalid_rate"] == 1.0


def test_edited_prompt_calls_again(cache):
    t = FakeTransport(['{"chosen_id": "1"}', '{"chosen_id": "2"}'])
    llm = LLM(cache, CONFIG, t)
    llm.call("resolver", PAYLOAD, MSGS, SCHEMA)
    r = llm.call("resolver", PAYLOAD, [{"role": "user", "content": "pick, edited"}], SCHEMA)
    assert r.data == {"chosen_id": "2"} and not r.cached and len(t.requests) == 2


def test_parse_json_strips_fence():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_http_body_for_vllm(monkeypatch):
    sent = {}

    class R:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 3}}

    def post(url, json=None, timeout=None):
        sent.update(url=url, body=json)
        return R()

    monkeypatch.setattr(llm_mod.requests, "post", post)
    out = llm_mod.http_transport("http://h:8000/v1/")({"model": "m1", "stage": "s", "messages": MSGS,
                                                       "schema": SCHEMA, "options": OPTS})
    assert out == ("{}", 3, None) and sent["url"] == "http://h:8000/v1/chat/completions"
    assert sent["body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert sent["body"]["response_format"]["json_schema"]["schema"] == SCHEMA


def test_health_check(monkeypatch, cache):
    class R:
        def raise_for_status(self): pass
        def json(self): return {"data": [{"id": "m1"}]}

    monkeypatch.setattr(llm_mod.requests, "get", lambda url, timeout=None: R())
    llm = LLM(cache, CONFIG, FakeTransport([]))
    llm.health_check(["m1"])
    with pytest.raises(RuntimeError, match="vllm serve"):
        llm.health_check(["m1", "m2"])

    def down(url, timeout=None):
        raise llm_mod.requests.ConnectionError("refused")
    monkeypatch.setattr(llm_mod.requests, "get", down)
    with pytest.raises(RuntimeError, match="not reachable"):
        llm.health_check(["m1"])
