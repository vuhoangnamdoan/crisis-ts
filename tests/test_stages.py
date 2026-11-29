"""Reader, Resolver, lookup + tie pass, sites (check, merge) and the whole Path 1 pipeline, with a fake
model and the fixture gazetteer."""

import json
import re

import pytest

from geoalign import pipeline
from geoalign.cache import Cache
from geoalign.geo import era5_cell
from geoalign.llm import LLM
from geoalign.stages.normalize import TWITTER_EPOCH_MS
from geoalign.records import Mention, ReaderOutput, Resolution, Site, Tweet
from geoalign.stages import lookup as LK
from geoalign.stages import reader as R
from geoalign.stages import resolver as RS
from geoalign.stages import sites as S
from geoalign.tools.boundaries import Boundaries
from geoalign.tools.gazetteer import Gazetteer

from .conftest import BBOX

PROFILES = {"e1": {"hazard": "Hurricane", "include": True, "countries": ["US"], "start": "2018-09-10",
                   "end": "2018-09-20", "bbox": BBOX}}
MODEL = "Qwen/Qwen3.5-9B"
CONFIG = {"base_url": "http://x/v1", "max_retries": 1,
          "sampling": {"no_thinking": {"temperature": 0, "seed": 0}, "thinking": {"temperature": 0.6, "seed": 0}},
          "thinking": {s: False for s in ("reader", "resolver", "resolver_tie")},
          "models": {s: MODEL for s in ("reader", "resolver", "resolver_tie")}}
CREATED = "Tue Sep 11 11:16:30 +0000 2018"
T1 = "Flooding in Florence, South Carolina tonight"
T2 = "Evacuation ordered for Dare County"
T3 = "Praying for everyone in the Carolinas"
T4 = "Water over the road in Conway and Wilmington, live from Raleigh"
T5 = "Flooding in Conway and Socastee"
T6 = "Old flood photo from Florence"          # posted before the event window


def m(text, level="local", role="event_site", qualifier=""):
    return {"text": text, "level": level, "role": role, "qualifier": qualifier}


READER_OUT = {
    T1: {"mentions": [m("Florence", qualifier="South Carolina")], "abstain": False},
    T2: {"mentions": [m("Dare County", "county")], "abstain": False},
    T3: {"mentions": [m("the Carolinas", "large"), m("Charleston")], "abstain": False},
    T4: {"mentions": [m("Conway"), m("Wilmington"), m("Raleigh", role="dateline")], "abstain": False},
    T5: {"mentions": [m("Conway"), m("Socastee")], "abstain": False},
}


def keep(idx, name, admin1, basis, quote, admin2=""):
    return {"idx": idx, "keep": True, "name": name, "admin1": admin1, "admin2": admin2,
            "country": "US", "basis": basis, "quote": quote, "reason": "r"}


def drop(idx):
    return {"idx": idx, "keep": False, "name": "", "admin1": "", "admin2": "",
            "country": "US", "basis": "none", "quote": "", "reason": "r"}


RESOLVER_OUT = {
    T1: [keep(0, "Florence", "South Carolina", "stated", "Flooding in Florence")],
    T2: [keep(0, "Dare County", "North Carolina", "single_place", "Evacuation ordered for Dare County")],
    T4: [keep(0, "Conway", "South Carolina", "event_knowledge", "Water over the road in Conway"),
         keep(1, "Wilmington", "", "event_knowledge", "Water over the road in Conway and Wilmington"),
         drop(2)],
    T5: [keep(0, "Conway", "South Carolina", "co_mention", "Flooding in Conway"),
         keep(1, "Socastee", "South Carolina", "co_mention", "Conway and Socastee")],
}


class FakeModel:
    """Answers by stage; records every request."""

    def __init__(self):
        self.requests, self.tie_answer = [], "first"

    def __call__(self, req):
        self.requests.append(req)
        user = req["messages"][-1]["content"]
        if req["stage"] == "reader":
            tweet = user.split("TWEET\n", 1)[1].strip()
            return json.dumps(READER_OUT[tweet]), 50, 20
        if req["stage"] == "resolver":
            tweet = re.search(r"Tweet: (.*)", user).group(1)
            return json.dumps({"places": RESOLVER_OUT[tweet]}), 80, 40
        if req["stage"] == "resolver_tie":
            ids = req["schema"]["properties"]["chosen_id"]["enum"]
            return json.dumps({"chosen_id": ids[0] if self.tie_answer == "first" else None, "reason": "r"}), 40, 5
        raise AssertionError(req["stage"])


def tid(t_ms: int, i: int = 0) -> str:
    return str(((t_ms - TWITTER_EPOCH_MS) << 22) + i)


def tweets():
    t = 1_536_664_590_000                   # 2018-09-11 11:16:30 UTC, inside the window
    out = [Tweet(tid(t, i), "e1", "Hurricane", txt, CREATED, "u", "c") for i, txt in enumerate([T1, T2, T3, T4, T5])]
    out.append(Tweet(tid(1_533_081_600_000), "e1", "Hurricane", T6, CREATED, "u", "c"))   # 2018-08-01
    return out


@pytest.fixture
def ctx(tmp_path, cache, gaz_db, gb_dir, thresholds):
    model = FakeModel()
    llm = LLM(cache, CONFIG, model)
    c = pipeline.Context(run="t", cache=cache, llm=llm, gazetteer=Gazetteer(gaz_db),
                         boundaries=Boundaries(gb_dir, tmp_path / "shapes", thresholds=thresholds),
                         thresholds=thresholds, profiles=PROFILES,
                         root=tmp_path / "run")
    c.fake = model
    return c


def by_tweet(ctx, stage):
    return {r["tweet_id"]: r for r in ctx.store(stage).read("e1")}


# ---- reader -------------------------------------------------------------------------------------
def test_recall_counts():
    gold = [{"text": "Bladen County", "type": "County"}, {"text": "North Carolina", "type": "State"},
            {"text": "Knoxville", "type": "City/town"}]
    ms = [Mention("#BladenCounty", 0, 13, "county", "event_site"), Mention("North Carolina", 14, 28, "large", "x")]
    assert R.recall_counts(gold, ms) == {"gold": 3, "gold_found": 2, "gold_local": 2, "gold_local_found": 1}


def test_locate_offsets():
    text = "Florence hits Florence County; florence"
    assert R.locate(text, ["Florence", "Florence County", "FLORENCE", "Tampa"]) == [
        (0, 8), (14, 29), (31, 39), None]


def test_build_output_drops_hallucination_and_invalid():
    out = R.build_output("1", T3, READER_OUT[T3])
    assert [x.text for x in out.mentions] == ["the Carolinas"]
    assert out.dropped == [{"text": "Charleston", "reason": "hallucinated_mention"}]
    bad = R.build_output("1", T3, None)
    assert bad.abstain and not bad.valid


def test_build_output_qualifier():
    out = R.build_output("1", T1, READER_OUT[T1])
    assert [(x.text, x.qualifier) for x in out.mentions] == [("Florence", "South Carolina")]
    made_up = {"mentions": [m("Florence", qualifier="Alabama")], "abstain": False}
    out = R.build_output("1", T1, made_up)
    assert out.mentions[0].qualifier == "" and out.dropped == [{"text": "Alabama", "reason": "hallucinated_qualifier"}]


# ---- resolver -----------------------------------------------------------------------------------
DIV = {"US": ["Alabama", "North Carolina", "South Carolina"]}


def test_resolver_schema_enums():
    sch = RS.build_schema([0, 2], DIV)
    arr = sch["properties"]["places"]
    assert arr["minItems"] == arr["maxItems"] == 2
    item = arr["items"]["properties"]
    assert item["idx"] == {"enum": [0, 2]} and item["country"] == {"enum": ["US"]}
    assert item["admin1"]["enum"] == ["Alabama", "North Carolina", "South Carolina", ""]


def test_resolver_parse_checks():
    tweet = "Flooding in Florence tonight"
    ok = keep(0, "Florence", "South Carolina", "stated", "flooding  in FLORENCE")      # case and spaces ignored
    made_up = keep(1, "Florence", "South Carolina", "stated", "roofs torn off")
    no_basis = dict(keep(2, "Florence", "South Carolina", "none", "Flooding"))
    wrong_state = keep(3, "Florence", "Tuscany", "stated", "Flooding")
    model_drop = dict(drop(4))
    out = RS.parse({"places": [ok, made_up, no_basis, wrong_state, model_drop, dict(ok, idx=0, name="dup")]},
                   [0, 1, 2, 3, 4, 5], tweet, DIV)
    assert [(r.keep, r.drop_reason) for r in out] == [
        (True, "none"), (False, "quote_not_found"), (False, "kept_without_fields"), (False, "admin1_country_mismatch"),
        (False, "by_model"), (False, "missing_answer")]
    assert out[0].name == "Florence"                                    # first answer for an idx wins
    assert [r.drop_reason for r in RS.parse(None, [0, 1], tweet, DIV)] == ["invalid_output"] * 2


def test_resolver_prompt_lists_mentions_and_states(ctx):
    pipeline.run_until(ctx, "resolver", tweets())
    req = next(r for r in ctx.fake.requests if r["stage"] == "resolver" and T4 in r["messages"][-1]["content"])
    user = req["messages"][-1]["content"]
    assert "2 | Raleigh | local | dateline | -" in user and "To resolve: 0, 1, 2" in user
    assert "US (United States): Alabama; Delaware; North Carolina; South Carolina" in user
    assert "Do not use your own memory" not in req["messages"][0]["content"]


# ---- lookup + tie pass --------------------------------------------------------------------------
def R0(name, admin1="", **kw):
    return Resolution(0, True, "none", name, admin1, kw.get("admin2", ""), "US", "stated", "q", "r")


def test_lookup_statuses(ctx):
    one = lambda r, level="local": LK.lookup_one(ctx, "e1", r, r.name or "x", level, "t")  # noqa: E731
    assert one(Resolution(0, False, "not_event_site")).status == "not_kept"
    assert one(R0("Nowhereville")).status == "no_match"
    single = one(R0("Florence", "South Carolina"))
    assert single.status == "single" and single.chosen.id == "4578737"
    same = one(R0("Conway", "South Carolina"))
    assert same.status == "same_cell" and same.chosen.id == "4574324" and same.n_rows == 2
    assert not any(r["stage"] == "resolver_tie" for r in ctx.fake.requests)     # no call for one cell
    tie = one(R0("Wilmington"))
    assert tie.status == "tie_llm" and tie.chosen.id == "4499379" and tie.n_rows == 2
    req = ctx.fake.requests[-1]
    assert req["stage"] == "resolver_tie" and req["schema"]["properties"]["chosen_id"] == {
        "enum": ["4499379", "4145381", None]}


def test_lookup_county_and_admin2(ctx):
    r = LK.lookup_one(ctx, "e1", R0("Dare County", "North Carolina"), "Dare County", "county", "t")
    assert r.status == "single" and r.chosen.id == "4462424"
    soft = LK.lookup_one(ctx, "e1", R0("Florence", "South Carolina", admin2="Nowhere County"), "Florence",
                         "local", "t")
    assert soft.status == "single"                                   # county is a soft hint


def test_tie_abstain_and_invalid(ctx):
    ctx.fake.tie_answer = "null"
    assert LK.lookup_one(ctx, "e1", R0("Wilmington"), "Wilmington", "local", "t").status == "tie_abstain"
    ctx.llm.transport = lambda req: (json.dumps({"chosen_id": "999", "reason": "r"}), 1, 1)
    bad = LK.lookup_one(ctx, "e1", R0("Wilmington"), "Wilmington", "local", "t2")
    assert bad.status == "tie_invalid" and bad.chosen is None


# ---- sites ----------------------------------------------------------------------------------------
def pt(sid, lat, lon, idx):
    return Site(sid, "place", "local", "gazetteer", sid, lat, lon, "A", cell=era5_cell(lat, lon),
                mention_idxs=[idx], mentions=[sid])


def test_merge_cells():
    a, b, c = pt("Conway", 33.836, -79.048, 0), pt("Socastee", 33.684, -79.001, 1), pt("Wilm", 34.226, -77.945, 2)
    out, reasons = S.merge_cells([a, b, c])
    assert [s.site_id for s in out] == ["Conway", "Wilm"]
    assert out[0].mention_idxs == [0, 1] and out[0].mentions == ["Conway", "Socastee"]
    assert reasons == [{"mention_idx": 1, "code": "merged_same_cell", "into": "Conway"}]


# ---- whole pipeline ------------------------------------------------------------------------------
def test_path1_end_to_end_and_replay(ctx, tmp_path):
    tw = tweets()
    counts = pipeline.run_until(ctx, "sites", tw)
    assert counts["normalize"]["out_of_window"] == 1 and counts["reader"]["out_of_window"] == 1
    assert counts["reader"]["hallucinated_mention"] == 1
    assert counts["resolver"]["calls"] == 4 and counts["resolver"]["no_call"] == 2
    assert counts["lookup"]["single"] == 3 and counts["lookup"]["same_cell"] == 2
    assert counts["lookup"]["tie_llm"] == 1 and counts["lookup"]["not_kept"] == 1
    s = by_tweet(ctx, "sites")
    s1, s2, s3, s4, s5, s6 = (s[t.tweet_id] for t in tw)
    assert s1["status"] == "linked" and s1["sites"][0]["site_id"] == "4578737"
    assert s1["sites"][0]["basis"] == "stated" and s1["sites"][0]["quote"] == "Flooding in Florence"
    assert s2["status"] == "linked" and s2["sites"][0]["tier"] == "B" and s2["sites"][0]["shape_ref"]
    assert s2["sites"][0]["cell"] is None
    assert s3["status"] == "dropped" and s3["tweet_reason"] == "no_path1_mention"
    assert [x["site_id"] for x in s4["sites"]] == ["4574324", "4499379"]
    assert {"mention_idx": 2, "code": "resolver_by_model"} in s4["reasons"]
    assert len(s5["sites"]) == 1 and s5["sites"][0]["mentions"] == ["Conway", "Socastee"]
    assert s6["status"] == "dropped" and s6["tweet_reason"] == "out_of_window"
    assert all(r["options"]["thinking"] is False for r in ctx.fake.requests)

    # Same run again: nothing pending, no model calls.
    n = len(ctx.fake.requests)
    pipeline.run_until(ctx, "sites", tw)
    assert len(ctx.fake.requests) == n
    # New run, same cache: every model call served from the cache.
    ctx2 = pipeline.Context(run="t2", cache=ctx.cache, llm=ctx.llm, gazetteer=ctx.gazetteer,
                            boundaries=ctx.boundaries, thresholds=ctx.thresholds,
                            profiles=PROFILES, root=tmp_path / "run2")
    pipeline.run_until(ctx2, "sites", tw)
    assert len(ctx.fake.requests) == n
    assert ctx2.store("sites").read("e1") == ctx.store("sites").read("e1")


def test_upstream_missing_is_reported(ctx):
    with pytest.raises(RuntimeError, match="needs 'normalize'"):
        pipeline.run_stage(ctx, "reader", tweets())


def test_missing_profile_field_is_reported(ctx):
    pipeline.run_until(ctx, "resolver", tweets())
    ctx.profiles = {"e1": dict(PROFILES["e1"], bbox=None)}
    with pytest.raises(ValueError, match="e1.bbox"):
        pipeline.run_stage(ctx, "lookup", tweets())


def test_no_shape_drops_tier_b(ctx):
    ctx.boundaries = None
    pipeline.run_until(ctx, "sites", tweets())
    s2 = by_tweet(ctx, "sites")[tweets()[1].tweet_id]
    assert s2["status"] == "dropped" and {"mention_idx": 0, "code": "no_shape"} in s2["reasons"]


def test_site_outside_event_box_dropped(ctx):
    ctx.profiles = {"e1": dict(PROFILES["e1"], bbox=[-84.5, 31.5, -80.5, 33.0])}   # south of every site
    pipeline.run_until(ctx, "sites", tweets())
    s1 = by_tweet(ctx, "sites")[tweets()[0].tweet_id]
    assert s1["status"] == "dropped" and s1["reasons"][0]["code"] == "outside_box"


def test_parallel_calls_give_the_same_results(ctx, tmp_path):
    tw = tweets()
    pipeline.run_until(ctx, "sites", tw)
    llm4 = LLM(Cache(tmp_path / "c4.sqlite"), dict(CONFIG, parallel=4), FakeModel())
    ctx4 = pipeline.Context(run="p4", cache=llm4.cache, llm=llm4, gazetteer=ctx.gazetteer,
                            boundaries=ctx.boundaries, thresholds=ctx.thresholds, profiles=PROFILES,
                            root=tmp_path / "run4")
    pipeline.run_until(ctx4, "sites", tw)
    for stage in ("reader", "resolver", "sites"):
        def key(r):
            return r["tweet_id"]
        strip = lambda rows: sorted(({k: v for k, v in r.items() if k != "cached"} for r in rows), key=key)  # noqa: E731
        assert strip(ctx4.store(stage).read("e1")) == strip(ctx.store(stage).read("e1"))


def test_in_parallel_raises_and_stops():
    from geoalign.stages import in_parallel

    class C:
        llm = type("L", (), {"config": {"parallel": 3}})()

    def fn(i):
        if i == 2:
            raise ValueError("boom")
        return i
    with pytest.raises(ValueError, match="boom"):
        list(in_parallel(C(), range(50), fn))


def test_no_reply_is_skipped_then_done_next_run(ctx, tmp_path):
    import requests

    class Flaky(FakeModel):                 # no reply for T1's Reader call and T2's Resolver call
        down = True

        def __call__(self, req):
            user = req["messages"][-1]["content"]
            if self.down and ((req["stage"] == "reader" and T1 in user) or
                              (req["stage"] == "resolver" and T2 in user)):
                raise requests.Timeout("read timed out")
            return super().__call__(req)

    flaky = Flaky()
    ctx.llm.transport = flaky
    tw = tweets()
    counts = pipeline.run_until(ctx, "sites", tw)
    assert counts["reader"]["no_reply"] == 1 and counts["resolver"]["no_reply"] == 1
    assert counts["router"]["held_back"] == 1 and counts["sites"]["held_back"] == 2
    assert tw[0].tweet_id not in by_tweet(ctx, "reader") and tw[1].tweet_id not in by_tweet(ctx, "resolver")
    assert tw[1].tweet_id not in by_tweet(ctx, "sites")

    flaky.down = False                      # next run: only the two skipped calls go to the model
    n = len(flaky.requests)
    counts = pipeline.run_until(ctx, "sites", tw)
    assert all("held_back" not in c and "no_reply" not in c for c in counts.values())
    assert len(flaky.requests) - n == 3     # T1 Reader, T1 Resolver, T2 Resolver

    clean = LLM(Cache(tmp_path / "c5.sqlite"), CONFIG, FakeModel())
    ctx5 = pipeline.Context(run="c5", cache=clean.cache, llm=clean, gazetteer=ctx.gazetteer,
                            boundaries=ctx.boundaries, thresholds=ctx.thresholds, profiles=PROFILES,
                            root=tmp_path / "run5")
    pipeline.run_until(ctx5, "sites", tw)
    strip = lambda rows: sorted(({k: v for k, v in r.items() if k != "cached"} for r in rows),  # noqa: E731
                                key=lambda r: r["tweet_id"])
    assert strip(ctx.store("sites").read("e1")) == strip(ctx5.store("sites").read("e1"))
