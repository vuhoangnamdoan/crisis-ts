"""Reader, Resolver (row pick), sites (check, merge) and the whole Path 1 pipeline, with a fake model and
the fixture gazetteer."""

import json
import re

import pytest

from geoalign import pipeline
from geoalign.cache import Cache
from geoalign.geo import era5_cell
from geoalign.llm import LLM
from geoalign.stages.normalize import TWITTER_EPOCH_MS
from geoalign.records import Candidate, GazResult, Mention, ReaderOutput, Site, Tweet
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
          "thinking": {s: False for s in ("reader", "resolver")},
          "models": {s: MODEL for s in ("reader", "resolver")}}
CREATED = "Tue Sep 11 11:16:30 +0000 2018"
T1 = "Flooding in Florence, South Carolina tonight"
T2 = "Evacuation ordered for Dare County"
T3 = "Praying for everyone in the Carolinas"
T4 = "Water over the road in Conway and Wilmington, live from Raleigh"
T5 = "Flooding in Conway and Socastee"
T6 = "Old flood photo from Florence"          # posted before the event window
T7 = "Rain bands over Greenville, shelters open in Wilmington"
T8 = "Water rising in #SocasteeSC #HurricaneFlorence"


def m(text, level="local", role="event_site", qualifier=""):
    return {"text": text, "level": level, "role": role, "qualifier": qualifier}


READER_OUT = {
    T1: {"mentions": [m("Florence", qualifier="South Carolina")], "abstain": False},
    T2: {"mentions": [m("Dare County", "county")], "abstain": False},
    T3: {"mentions": [m("the Carolinas", "large")], "abstain": False},
    T4: {"mentions": [m("Conway"), m("Wilmington"), m("Raleigh", role="dateline")], "abstain": False},
    T5: {"mentions": [m("Conway"), m("Socastee")], "abstain": False},
    T7: {"mentions": [m("Greenville"), m("Wilmington", role="destination")], "abstain": False},
    T8: {"mentions": [m("Socastee", qualifier="SC")], "abstain": False},   # the Reader skips #HurricaneFlorence
}


def pick(idx, chosen_id):
    return {"idx": idx, "reason": "r", "chosen_id": chosen_id}


RESOLVER_OUT = {                            # only mentions with rows in several ERA5 cells are sent
    T4: [pick(1, "4499379")],               # Wilmington (event_site): NC
    T7: [pick(0, "4469160"),                # Greenville: NC
         pick(1, "4145381")],               # Wilmington (destination): DE, outside the event area
}


class FakeModel:
    """Answers by stage; records every request."""

    def __init__(self):
        self.requests = []

    def __call__(self, req):
        self.requests.append(req)
        user = req["messages"][-1]["content"]
        if req["stage"] == "reader":
            tweet = user.split("TWEET\n", 1)[1].strip()
            return json.dumps(READER_OUT[tweet]), 50, 20
        if req["stage"] == "resolver":
            tweet = re.search(r"Tweet: (.*)", user).group(1)
            return json.dumps({"picks": RESOLVER_OUT[tweet]}), 80, 40
        raise AssertionError(req["stage"])


def tid(t_ms: int, i: int = 0) -> str:
    return str(((t_ms - TWITTER_EPOCH_MS) << 22) + i)


def tweets():
    t = 1_536_664_590_000                   # 2018-09-11 11:16:30 UTC, inside the window
    out = [Tweet(tid(t, i), "e1", "Hurricane", txt, CREATED, "u", "c") for i, txt in enumerate([T1, T2, T3, T4, T5])]
    out.append(Tweet(tid(1_533_081_600_000), "e1", "Hurricane", T6, CREATED, "u", "c"))   # 2018-08-01
    out += [Tweet(tid(t, i), "e1", "Hurricane", txt, CREATED, "u", "c") for i, txt in [(7, T7), (8, T8)]]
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
def test_build_output():
    out = R.build_output("1", {"mentions": [m(" Fort McMurray "), m("x", level="planet"), m("", role="origin"),
                                            m("Florence", qualifier=" South Carolina ")], "abstain": False})
    assert [(x.text, x.qualifier) for x in out.mentions] == [("Fort McMurray", ""), ("Florence", "South Carolina")]
    bad = R.build_output("1", None)
    assert bad.abstain and not bad.valid and bad.dropped == [{"text": "", "reason": "invalid_output"}]


# ---- resolver -----------------------------------------------------------------------------------
def cand(cid, name="Wilmington"):
    return Candidate(cid, name, "P.PPL", ["United States", "North Carolina", ""], "exact", 1, 34.2, -77.9, True, 0.0)


TODO = [GazResult(0, "pick", "crisis", "event_site", rows=[cand("1"), cand("2")], n_rows=2),
        GazResult(2, "pick", "crisis", "destination", rows=[cand("3"), cand("4")], n_rows=5)]


def test_resolver_schema_enums():
    sch = RS.build_schema(TODO)
    arr = sch["properties"]["picks"]
    assert arr["minItems"] == arr["maxItems"] == 2
    item = arr["items"]["properties"]
    assert item["idx"] == {"enum": [0, 2]} and item["chosen_id"] == {"enum": ["1", "2", "3", "4", None]}


def test_resolver_parse_checks():
    out = RS.parse({"picks": [pick(0, "2"), pick(0, "1"), pick(2, "1")]}, TODO)   # "1" is not in idx 2's list
    assert [(p.status, p.chosen and p.chosen.id) for p in out] == [("picked", "2"), ("invalid", None)]
    assert out[0].group == "crisis" and out[1].role == "destination" and out[1].n_rows == 5
    assert [p.status for p in RS.parse({"picks": [pick(2, None)]}, TODO)] == ["missing_answer", "none"]
    assert [p.status for p in RS.parse(None, TODO)] == ["invalid", "invalid"]


def test_resolver_prompt_lists_candidates(ctx):
    pipeline.run_until(ctx, "resolver", tweets())
    reqs = [r for r in ctx.fake.requests if r["stage"] == "resolver"]
    assert len(reqs) == 2                                   # T4 (Wilmington) and T7; the rest settled by code
    user = next(r for r in reqs if T7 in r["messages"][-1]["content"])["messages"][-1]["content"]
    assert "1 | Wilmington | local | destination | -" in user
    assert 'idx 0: "Greenville" (local, event_site)' in user
    assert "4469160 | Greenville | P.PPLA2 | United States > North Carolina | 90000 | yes | 0" in user
    assert "4145381 | Wilmington | P.PPLA2 | United States > Delaware | 70000 | no |" in user
    assert all(r["options"]["thinking"] is False for r in reqs)


# ---- sites ----------------------------------------------------------------------------------------
def pt(sid, lat, lon, idx, role="event_site", group="crisis"):
    return Site(sid, "place", "local", "gazetteer", sid, lat, lon, "A", cell=era5_cell(lat, lon), group=group,
                how="auto", mention_idxs=[idx], mentions=[sid], roles=[role])


def test_merge_cells():
    a = pt("Conway", 33.836, -79.048, 0, "dateline", "non_crisis")
    b, c = pt("Socastee", 33.684, -79.001, 1), pt("Wilm", 34.226, -77.945, 2)
    out, reasons = S.merge_cells([a, b, c])
    assert [s.site_id for s in out] == ["Conway", "Wilm"]
    assert out[0].mention_idxs == [0, 1] and out[0].mentions == ["Conway", "Socastee"]
    assert out[0].roles == ["dateline", "event_site"] and out[0].group == "crisis"    # crisis if any is
    assert reasons == [{"mention_idx": 1, "code": "merged_same_cell", "into": "Conway"}]


# ---- whole pipeline ------------------------------------------------------------------------------
def test_path1_end_to_end_and_replay(ctx, tmp_path):
    tw = tweets()
    counts = pipeline.run_until(ctx, "sites", tw)
    assert counts["normalize"]["out_of_window"] == 1 and counts["reader"]["out_of_window"] == 1
    g = counts["gazetteer"]
    assert (g["auto"], g["pick"], g["no_row"]) == (6, 3, 1) and "event_name" not in g
    assert g["non_crisis_no_row"] == 1                                       # Raleigh (dateline)
    r = counts["resolver"]
    assert r["calls"] == 2 and r["no_call"] == 6 and (r["auto"], r["picked"]) == (6, 3)
    s = by_tweet(ctx, "sites")
    s1, s2, s3, s4, s5, s6, s7, s8 = (s[t.tweet_id] for t in tw)
    assert s1["status"] == "linked" and s1["sites"][0]["site_id"] == "4578737"         # qualifier as state
    assert (s1["sites"][0]["how"], s1["sites"][0]["group"], s1["sites"][0]["roles"]) == ("auto", "crisis",
                                                                                         ["event_site"])
    assert s2["status"] == "linked" and s2["sites"][0]["tier"] == "B" and s2["sites"][0]["shape_ref"]
    assert s2["sites"][0]["cell"] is None
    assert s3["status"] == "dropped" and s3["tweet_reason"] == "no_path1_mention"
    assert [x["site_id"] for x in s4["sites"]] == ["4574324", "4499379"]     # Wilmington: picked NC
    assert {"mention_idx": 2, "code": "gazetteer_no_row"} in s4["reasons"]   # no Raleigh row
    assert len(s5["sites"]) == 1 and s5["sites"][0]["mentions"] == ["Conway", "Socastee"]
    assert s6["status"] == "dropped" and s6["tweet_reason"] == "out_of_window"
    assert [x["site_id"] for x in s7["sites"]] == ["4469160", "4145381"]     # destination outside the area kept
    assert [x["how"] for x in s7["sites"]] == ["picked", "picked"] and s7["sites"][1]["roles"] == ["destination"]
    assert [x["site_id"] for x in s8["sites"]] == ["4597200"]                # qualifier "SC" as state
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
    pipeline.run_until(ctx, "router", tweets())
    ctx.profiles = {"e1": dict(PROFILES["e1"], bbox=None)}
    with pytest.raises(ValueError, match="e1.bbox"):
        pipeline.run_stage(ctx, "gazetteer", tweets())


def test_no_shape_drops_tier_b(ctx):
    ctx.boundaries = None
    pipeline.run_until(ctx, "sites", tweets())
    s2 = by_tweet(ctx, "sites")[tweets()[1].tweet_id]
    assert s2["status"] == "dropped" and {"mention_idx": 0, "code": "no_shape"} in s2["reasons"]


def test_crisis_place_outside_event_area_kept(ctx):
    ctx.profiles = {"e1": dict(PROFILES["e1"], bbox=[-84.5, 31.5, -80.5, 33.0])}   # south of every site
    pipeline.run_until(ctx, "sites", tweets())
    s1 = by_tweet(ctx, "sites")[tweets()[0].tweet_id]
    assert s1["status"] == "linked" and s1["sites"][0]["site_id"] == "4578737"     # event_site: kept


def test_check_box():
    a, b = pt("In", 33.84, -79.05, 0), pt("Far", 39.75, -75.55, 1, "dateline", "non_crisis")
    c = pt("FarCrisis", 39.75, -75.55, 2, "destination")
    kept, reasons = S.check_box([a, b, c], [-84.5, 31.5, -75.0, 37.0], 50)
    assert [s.site_id for s in kept] == ["In", "FarCrisis"] and reasons[0]["code"] == "outside_box"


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

    class Flaky(FakeModel):                 # no reply for T1's Reader call and T7's Resolver call
        down = True

        def __call__(self, req):
            user = req["messages"][-1]["content"]
            if self.down and ((req["stage"] == "reader" and T1 in user) or
                              (req["stage"] == "resolver" and T7 in user)):
                raise requests.Timeout("read timed out")
            return super().__call__(req)

    flaky = Flaky()
    ctx.llm.transport = flaky
    tw = tweets()
    counts = pipeline.run_until(ctx, "sites", tw)
    assert counts["reader"]["no_reply"] == 1 and counts["resolver"]["no_reply"] == 1
    assert counts["router"]["held_back"] == 1 and counts["sites"]["held_back"] == 2
    assert tw[0].tweet_id not in by_tweet(ctx, "reader") and tw[6].tweet_id not in by_tweet(ctx, "resolver")
    assert tw[6].tweet_id not in by_tweet(ctx, "sites")

    flaky.down = False                      # next run: only the two skipped calls go to the model
    n = len(flaky.requests)
    counts = pipeline.run_until(ctx, "sites", tw)
    assert all("held_back" not in c and "no_reply" not in c for c in counts.values())
    assert len(flaky.requests) - n == 2     # T1 Reader, T7 Resolver (T1 needs no Resolver)

    clean = LLM(Cache(tmp_path / "c5.sqlite"), CONFIG, FakeModel())
    ctx5 = pipeline.Context(run="c5", cache=clean.cache, llm=clean, gazetteer=ctx.gazetteer,
                            boundaries=ctx.boundaries, thresholds=ctx.thresholds, profiles=PROFILES,
                            root=tmp_path / "run5")
    pipeline.run_until(ctx5, "sites", tw)
    strip = lambda rows: sorted(({k: v for k, v in r.items() if k != "cached"} for r in rows),  # noqa: E731
                                key=lambda r: r["tweet_id"])
    assert strip(ctx.store("sites").read("e1")) == strip(ctx5.store("sites").read("e1"))


def test_evaluate_counts(ctx):  # noqa: F811
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("evaluate", Path(__file__).parents[1] / "scripts/evaluate.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    pipeline.run_until(ctx, "sites", tweets())
    t = ev.summarize(ctx.root)["TOTAL"]
    assert (t["linked"], t["sites"]) == (6, 8) and t["local"] + t["county"] == t["sites"]
    assert t["crisis"] + t["non_crisis"] == t["sites"]
    assert t["places"] <= t["sites"] and t["locations"] <= t["places"] and t["windows"] >= t["locations"]
