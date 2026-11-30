"""Gazetteer step (stage 2): event names, mention cleaning, role groups, candidate rows, auto/pick; stage
numbers; the run stops when vLLM is down."""

import pytest
import requests

from geoalign import levels as L
from geoalign import pipeline
from geoalign.llm import LLM
from geoalign.records import Mention, ReaderOutput
from geoalign.stages import gazetteer as G

from .test_stages import CONFIG, ctx, tweets  # noqa: F401

WORDS = ["fire", "fires", "wildfire", "flood", "floods", "hurricane", "storm"]


def test_event_names():
    ev = "hurricane_florence_2018"
    assert G.storm_name(ev) == "florence" and G.storm_name("midwestern_us_floods_2019") is None
    assert G.storm_name("cyclone_idai_2019") == "idai"
    for t in ("#CampFire", "#FortMacFire", "#AthensFires", "#KeralaFloodRelief", "Camp Fire", "#Florence"):
        assert G.is_event_name(t, ev, WORDS), t
    for t in ("Florence", "#FortMcMurray", "Paradise", "Fireside Lane"):
        assert not G.is_event_name(t, ev, WORDS), t


ABBR = {"St": "Saint", "Ft": "Fort", "Mt": "Mount"}


def test_variants_and_abbreviations():
    v = G.variants
    assert v("New Bern", None, ABBR) == [("New Bern", None)]
    assert v("#Socastee", None, ABBR) == [("Socastee", None)]
    assert v("Florence", "South Carolina", ABBR) == [("Florence", "South Carolina"), ("Florence", None)]
    assert v("St. Johns County", "Florida", ABBR) == [("St. Johns County", "Florida"), ("Saint Johns County", "Florida"),
                                                      ("St. Johns County", None), ("Saint Johns County", None)]
    assert [G.expand(n, ABBR) for n in ("Ft McMurray", "Port St. Lucie", "Main St", "mt. Pleasant", "Stanley")] == [
        "Fort McMurray", "Port Saint Lucie", "Main St", "Mount Pleasant", "Stanley"]


def test_auto_codes():
    assert L.auto_ok("P.PPL") and L.auto_ok("A.ADM2") and L.auto_ok("T.ISL")
    assert not L.auto_ok("S.FRM") and not L.auto_ok("A.ADM1") and not L.auto_ok("H.STM")


def decide(ctx, text, role="event_site", level="local", qualifier=""):  # noqa: F811
    rd = ReaderOutput("1", [Mention(text, level, role, qualifier)])
    states = {n.lower(): n for n in ctx.gazetteer.admin1_names("US")}
    return G.decide(ctx, "e1", 0, level, rd, states, ctx.gazetteer.admin1_codes("US"))


def test_decide(ctx, monkeypatch):  # noqa: F811
    assert decide(ctx, "Socastee").status == "auto"
    assert decide(ctx, "Socastee", qualifier="SC").chosen.id == "4597200"         # state code as qualifier
    assert decide(ctx, "Mt Dare County", level="county").status == "no_row"     # expanded name: still no row
    tie = decide(ctx, "Greenville")
    assert tie.status == "pick" and [c.id for c in tie.rows] == ["4469160", "4580543"]   # two ERA5 cells
    assert decide(ctx, "Greenville", qualifier="South Carolina").chosen.id == "4580543"   # qualifier as state
    dare = decide(ctx, "Dare")                  # the church in Alabama is not a town; no town: Dare County
    assert dare.status == "pick" and [c.id for c in dare.rows] == ["4462424", "4060000"]  # in-area row first
    assert decide(ctx, "Nowhereville").status == "no_row"
    assert decide(ctx, "#CampFire").status == "event_name"
    wrong_state = decide(ctx, "Florence", qualifier="Alabama")                   # Florence AL: outside the area
    assert wrong_state.status == "pick" and [c.id for c in wrong_state.rows] == ["4578737", "4062577"]
    other_level = decide(ctx, "Florence County")                                 # read as local, is a county
    assert other_level.chosen.id == "4600000" and other_level.level_relaxed
    monkeypatch.setattr(G.L, "auto_ok", lambda code: False)                      # e.g. a building or a farm
    assert decide(ctx, "Socastee").status == "pick"


def test_role_groups(ctx):  # noqa: F811
    """crisis: rows in the event countries, in-area first; non_crisis: only rows in the event area."""
    site = decide(ctx, "Wilmington")
    assert (site.group, site.status, site.n_rows) == ("crisis", "pick", 2)
    assert [c.id for c in site.rows] == ["4499379", "4145381"]                   # NC (in area) before DE
    for role in ("origin", "destination"):
        assert decide(ctx, "Wilmington", role=role).group == "crisis"
    dl = decide(ctx, "Wilmington", role="dateline")
    assert (dl.group, dl.status, dl.chosen.id) == ("non_crisis", "auto", "4499379")   # DE is outside the area
    assert decide(ctx, "Wilmington", role="mention_only").group == "non_crisis"
    ctx.profiles = {"e1": dict(ctx.profiles["e1"], bbox=[-84.5, 31.5, -80.5, 33.0])}   # south of every row
    assert decide(ctx, "Socastee", role="dateline").status == "no_row"
    far = decide(ctx, "Socastee", role="destination")
    assert far.status == "auto" and far.chosen.id == "4597200"                    # crisis: kept outside the area


def test_candidates_capped(ctx):  # noqa: F811
    ctx.thresholds["gazetteer"]["max_candidates"] = 1
    g = decide(ctx, "Wilmington")
    assert g.n_rows == 2 and [c.id for c in g.rows] == ["4499379"]


def test_stage_numbers():
    assert pipeline.STEPS == {1: ["normalize", "reader"], 2: ["router", "gazetteer"], 3: ["resolver"],
                              4: ["sites"], 5: ["weather"], 6: ["link"]}
    assert [s for n in sorted(pipeline.STEPS) for s in pipeline.STEPS[n]] == pipeline.ORDER


def test_stage_alone_needs_the_step_before(ctx):  # noqa: F811
    pipeline.run_until(ctx, "router", tweets())                  # steps 1 and half of 2 done, gazetteer not
    with pytest.raises(RuntimeError, match="needs 'gazetteer'"):
        pipeline.run_stage(ctx, "resolver", tweets())


def test_vllm_down_stops_the_run(cache):
    def down(req):
        raise requests.ConnectionError("Connection refused")
    with pytest.raises(RuntimeError, match="vLLM not reachable"):
        LLM(cache, CONFIG, down).call("reader", {"tweet": "t"}, [{"role": "user", "content": "x"}], {})
