"""Prompt files, schemas, levels table and the split (router)."""

import jsonschema
import pytest

from geoalign import levels as L
from geoalign import llm
from geoalign.records import BASES, LEVELS, ROLES, Mention, ReaderOutput
from geoalign.stages.router import route

FIELDS = {
    "reader": {"event_summary": "e", "tweet": "t"},
    "resolver": {"event_summary": "e", "tweet": "t", "mention_table": "0 | Florence | local | event_site | -",
                 "resolve_idx": "0", "admin1_list": "US (United States): South Carolina"},
    "resolver_tie": {"tweet": "t", "event_summary": "e", "mention": "m", "level": "local", "reading": "r",
                     "basis": "stated", "reason": "r", "candidate_table": "1 | a"},
}


@pytest.mark.parametrize("stage", sorted(FIELDS))
def test_render_and_schema(stage):
    msgs = llm.render(stage, **FIELDS[stage])
    assert msgs[0]["role"] == "system" and "Never write coordinates" in msgs[0]["content"]
    assert "$" not in msgs[1]["content"]
    jsonschema.Draft202012Validator.check_schema(llm.schema(stage))


def test_missing_field_raises():
    with pytest.raises(KeyError):
        llm.render("reader", tweet="t")


def test_schema_copy_is_independent():
    s = llm.schema("resolver_tie")
    s["properties"]["chosen_id"] = {"enum": ["1", None]}
    assert llm.schema("resolver_tie")["properties"]["chosen_id"] == {"type": ["string", "null"]}


def test_resolver_schema_bases_match_records():
    item = llm.schema("resolver")["properties"]["places"]["items"]["properties"]
    assert set(item["basis"]["enum"]) == set(BASES) | {"none"}
    assert "drop_reason" not in item and list(item)[:3] == ["idx", "reason", "keep"]


def test_reader_schema_levels_match_records():
    s = llm.schema("reader")["properties"]["mentions"]["items"]["properties"]
    assert set(s["level"]["enum"]) == set(LEVELS) and set(s["role"]["enum"]) == set(ROLES)


def test_levels_table():
    assert set(L.config()["levels"]) == {"local", "county"}
    assert L.searched("local") and L.searched("county") and not L.searched("large")
    assert L.feature_ok("local", "P.PPLA2") and L.feature_ok("local", "T.ISL") and not L.feature_ok("local", "A.ADM2")
    assert L.feature_ok("county", "A.ADM2") and not L.feature_ok("county", "P.PPL")
    assert [L.tier_of_code(c) for c in ("P.PPL", "S.SCH", "A.ADM2", "T.ISL")] == ["A", "A", "B", "B"]
    assert [L.outline_kind(c) for c in ("P.PPL", "A.ADM3", "T.ISLS")] == [None, "admin", "island"]


# ---- split (router) ----------------------------------------------------------------------------
PATH1 = {"local", "county"}


@pytest.mark.parametrize("level", LEVELS)
@pytest.mark.parametrize("role", ROLES)
def test_route_every_role_level(level, role):
    out = route(ReaderOutput("1", [Mention("x", 0, 1, level, role)]))
    if level in PATH1:                      # any role: the Resolver decides
        assert out.path1 == [{"mention_idx": 0, "level": level}]
    else:
        assert out.path1 == [] and out.dropped == [{"mention_idx": 0, "reason": f"level_{level}"}]


def test_route_tiers_and_mixed():
    rd = ReaderOutput("1", [Mention("Wilmington", 0, 10, "local", "dateline"),
                            Mention("Dare County", 11, 22, "county", "event_site"),
                            Mention("North Carolina", 27, 41, "large", "event_site"),
                            Mention("Virginia", 42, 50, "large", "origin")])
    out = route(rd)
    assert out.path1 == [{"mention_idx": 0, "level": "local"}, {"mention_idx": 1, "level": "county"}]
    assert [d["reason"] for d in out.dropped] == ["level_large", "level_large"]


def test_route_state_as_qualifier():
    rd = ReaderOutput("1", [Mention("Florence", 0, 8, "local", "event_site", qualifier="South Carolina"),
                            Mention("South Carolina", 10, 24, "large", "event_site")])
    out = route(rd)
    assert out.path1 == [{"mention_idx": 0, "level": "local"}]
    assert out.dropped == [{"mention_idx": 1, "reason": "qualifier"}]


def test_route_abstain_sends_nothing():
    out = route(ReaderOutput("1", abstain=True))
    assert out.path1 == [] and out.dropped == []


def test_route_out_of_window():
    out = route(ReaderOutput("1", [Mention("Florence", 0, 8, "local", "event_site")]), in_window=False)
    assert out.tweet_reason == "out_of_window" and out.path1 == []


def test_tie_schema_reason_first():
    assert list(llm.schema("resolver_tie")["properties"]) == ["reason", "chosen_id"]
