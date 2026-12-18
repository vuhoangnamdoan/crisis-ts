"""Path 2 (event-level site): Wikipedia + model + gazetteer, and the assembly into a second run.
Fake model, fake Wikipedia, the fixture gazetteer. No network."""

import json
import re

import pytest

from geoalign import pipeline
from geoalign.llm import LLM
from geoalign.records import Normalized, Site, SitesOutput, WeatherOutput, WeatherWindow, to_dict
from geoalign.stages import event_site as ES
from geoalign.tools.boundaries import Boundaries
from geoalign.tools.gazetteer import Gazetteer

from .test_stages import CONFIG, MODEL, PROFILES, tid, tweets  # noqa: F401

TEXT = ("Hurricane X made landfall in North Carolina. The worst flooding was in Wilmington, where the river "
        "crested. Damage was also reported inland.")
QUOTE = "The worst flooding was in Wilmington, where the river crested."
ANSWER = {}          # per test: the event_place answer


def place(text, level="local", qualifier="", quote=QUOTE):
    return {"abstain": False, "place": {"text": text, "level": level, "qualifier": qualifier,
                                        "quote": quote, "reason": "main impact area"}}


class FakeWiki:
    def __init__(self, text=TEXT):
        self.text = text
        self.queries = []

    def lead(self, query):
        self.queries.append(query)
        return {"query": query, "title": "Hurricane X" if self.text else None,
                "url": "https://en.wikipedia.org/wiki/Hurricane_X", "text": self.text}


class FakeModel:
    def __init__(self):
        self.requests = []

    def __call__(self, req):
        self.requests.append(req)
        if req["stage"] == "event_place":
            return json.dumps(ANSWER["a"]), 100, 40
        if req["stage"] == "resolver":     # the event's supporting sentence is shown as the tweet
            user = req["messages"][-1]["content"]
            assert re.search(r"Tweet: The worst flooding", user)
            ids = re.findall(r"^(\d+) \| Wilmington", user, re.M)
            nc = "4499379"
            return json.dumps({"picks": [{"idx": 0, "reason": "NC, in the event area",
                                          "chosen_id": nc if nc in ids else None}]}), 80, 20
        raise AssertionError(req["stage"])


@pytest.fixture
def ctx(tmp_path, cache, gaz_db, gb_dir, thresholds):
    cfg = {**CONFIG, "models": {**CONFIG["models"], "event_place": MODEL},
           "thinking": {**CONFIG["thinking"], "event_place": False}}
    model = FakeModel()
    c = pipeline.Context(run="t", cache=cache, llm=LLM(cache, cfg, model), gazetteer=Gazetteer(gaz_db),
                         boundaries=Boundaries(gb_dir, tmp_path / "shapes", thresholds=thresholds),
                         thresholds=thresholds, profiles=PROFILES, root=tmp_path / "run2")
    c.fake = model
    return c


def test_quote_must_be_in_text():
    assert ES.quote_in_text(QUOTE, TEXT)
    assert ES.quote_in_text("the worst   flooding was in WILMINGTON, where the river crested.", TEXT)
    assert not ES.quote_in_text("Flooding was worst in Raleigh.", TEXT)
    assert not ES.quote_in_text("  ", TEXT)


def test_query_uses_profile_title():
    assert ES.query_for("hurricane_irma_2017", {}) == "hurricane irma 2017"
    assert ES.query_for("e", {"wikipedia_title": "Hurricane Irma"}) == "Hurricane Irma"


def test_ambiguous_name_goes_to_resolver(ctx):
    ANSWER["a"] = place("Wilmington")                 # two Wilmington rows (NC, DE), two ERA5 cells
    rec = ES.decide_event(ctx, FakeWiki(), "e1")
    assert rec["status"] == "ok" and rec["site"]["site_id"] == "4499379" and rec["site"]["how"] == "event_picked"
    assert rec["site"]["group"] == "event" and rec["site"]["tier"] == "A" and rec["site"]["cell"]
    assert rec["wikipedia"]["title"] == "Hurricane X"
    assert [r["stage"] for r in ctx.fake.requests] == ["event_place", "resolver"]


def test_qualifier_settles_by_code(ctx):
    ANSWER["a"] = place("Wilmington", qualifier="North Carolina")     # one row left: no resolver call
    rec = ES.decide_event(ctx, FakeWiki(), "e1")
    assert rec["status"] == "ok" and rec["site"]["how"] == "event_auto"
    assert [r["stage"] for r in ctx.fake.requests] == ["event_place"]


def test_one_cell_is_settled_by_code(ctx):
    ANSWER["a"] = place("Conway", quote=QUOTE)       # two Conway rows in one ERA5 cell: no resolver call
    rec = ES.decide_event(ctx, FakeWiki(), "e1")
    assert rec["status"] == "ok" and rec["site"]["how"] == "event_auto"
    assert [r["stage"] for r in ctx.fake.requests] == ["event_place"]


@pytest.mark.parametrize("answer,status", [
    ({"abstain": True, "place": {"text": "", "level": "local", "qualifier": "", "quote": "", "reason": "none"}},
     "abstain"),
    (place("Wilmington", quote="Invented sentence that is not on the page."), "bad_quote"),
    (place("Nowhereville"), "no_row"),
    ({"abstain": False}, "invalid"),
])
def test_failures_leave_no_site(ctx, answer, status):
    ANSWER["a"] = answer
    rec = ES.decide_event(ctx, FakeWiki(), "e1")
    assert rec["status"] == status and rec["site"] is None


def test_no_page(ctx):
    rec = ES.decide_event(ctx, FakeWiki(text=""), "e1")
    assert rec["status"] == "no_page" and ctx.fake.requests == []


def test_run_writes_and_resumes(ctx):
    ANSWER["a"] = place("Wilmington")
    assert ES.run(ctx, FakeWiki(), ["e1"]) == {"ok": 1}
    assert ES.read_record(ctx, "e1")["site"]["name"] == "Wilmington"
    assert ES.run(ctx, FakeWiki(), ["e1"]) == {"cached": 1}


# ---- assembly --------------------------------------------------------------------------------------
def _main_ctx(ctx, tmp_path):
    main = pipeline.Context(run="m", cache=ctx.cache, thresholds=ctx.thresholds, profiles=PROFILES,
                            root=tmp_path / "main")
    ts = tweets()[:3]
    for t, (status, reason) in zip(ts, [("dropped", "no_path1_mention"), ("dropped", "no_site"),
                                        ("linked", None)]):
        main.store("normalize").append("e1", [Normalized(t.tweet_id, t.text, t.text, 1_536_664_590_000,
                                                         1_536_664_590_000, 0.0)])
        main.store("sites").append("e1", [SitesOutput(t.tweet_id, status, tweet_reason=reason)])
    return main, ts


def test_targets_are_no_mention_tweets_only(ctx, tmp_path):
    main, ts = _main_ctx(ctx, tmp_path)
    assert [t.tweet_id for t in ES.target_tweets(main, ts)] == [ts[0].tweet_id]
    assert [t.tweet_id for t in ES.target_tweets(main, ts, include_no_site=True)] == [ts[0].tweet_id, ts[1].tweet_id]


def test_build_sites_and_link(ctx, tmp_path):
    ANSWER["a"] = place("Wilmington")
    ES.run(ctx, FakeWiki(), ["e1"])
    main, ts = _main_ctx(ctx, tmp_path)
    targets = ES.target_tweets(main, ts)
    assert ES.build_sites(main, ctx, targets) == {"linked": 1}
    so = ctx.store("sites").read("e1")[0]
    assert so["status"] == "linked" and so["sites"][0]["group"] == "event"
    assert ctx.store("normalize").done_ids("e1") == {targets[0].tweet_id}
    # a complete window and an incomplete one
    site = Site(**{k: v for k, v in so["sites"][0].items()})
    win = WeatherWindow(0, site.site_id, "A", 1, 2, 20, 6, {}, {}, True)
    ctx.store("weather").append("e1", [WeatherOutput(targets[0].tweet_id, "done", [win])])
    assert ES.link(ctx, targets) == {"linked": 1, "links": 1}
    row = ctx.store("link").read("e1")[0]
    assert row["links"][0]["site"]["how"] == "event_picked"
    assert row["links"][0]["reason"].startswith("event_fallback; wikipedia 'Hurricane X'")
    assert row["links"][0]["models"] == {"event_place": MODEL}


def test_event_without_site_drops_its_tweets(ctx, tmp_path):
    ANSWER["a"] = place("Nowhereville")
    ES.run(ctx, FakeWiki(), ["e1"])
    main, ts = _main_ctx(ctx, tmp_path)
    targets = ES.target_tweets(main, ts)
    assert ES.build_sites(main, ctx, targets) == {"dropped": 1, "event_site_no_row": 1}
    ctx.store("weather").append("e1", [WeatherOutput(targets[0].tweet_id, "skipped")])
    assert ES.link(ctx, targets) == {"dropped": 1, "links": 0}
    assert ctx.store("link").read("e1")[0]["drop"]["reason_code"] == "event_site_no_row"
