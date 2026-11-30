"""records (shared types) and store (data in and out)."""

import json

import pytest

from geoalign import store
from geoalign.records import Link, Mention, ReaderOutput, Site, Tweet, from_dict, to_dict


# ---- records --------------------------------------------------------------------------------
def test_round_trip_nested():
    r = ReaderOutput("1", [Mention("Dare County", "county", "event_site")], False)
    back = from_dict(ReaderOutput, json.loads(json.dumps(to_dict(r))))
    assert back == r
    assert isinstance(back.mentions[0], Mention)


def test_round_trip_link_with_site():
    s = Site("gn:4464368", "place", "county", "gazetteer", "Dare County", 35.6, -75.8, "B",
             shape_ref="shapes/x.geojson", group="crisis", how="auto", mention_idxs=[0], mentions=["Dare County"],
             roles=["event_site"])
    link = Link("1", 0, "hurricane_florence_2018", 123, s, {"resolver": "m"}, "ok")
    back = from_dict(Link, json.loads(json.dumps(to_dict(link))))
    assert back == link and isinstance(back.site, Site)


def test_unknown_field_rejected():
    with pytest.raises(ValueError, match="unknown fields"):
        from_dict(Mention, {"text": "x", "start": 0, "end": 1, "level": "local", "role": "event_site", "extra": 1})


# ---- store: corpus ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tweets():
    return store.load_tweets()


def test_included_events_exclude_quakes():
    ev = store.included_events()
    assert len(ev) == 14
    assert not any("earthquake" in e for e in ev)


def test_load_counts(tweets):
    assert len(tweets) == 12579
    assert len({t.tweet_id for t in tweets}) == 12579
    assert len(store.load_tweets(store.event_profiles().keys())) == 16851


# ---- store: stage outputs and resume ------------------------------------------------------------
def _tw(i, event="e1"):
    return Tweet(str(i), event, "Flood", "t", "Tue Sep 11 06:22:57 +0000 2018", "u", "c")


def test_stage_store_append_and_pending(tmp_path):
    st = store.StageStore("reader", root=tmp_path)
    tw = [_tw(1), _tw(2), _tw(3, "e2")]
    assert len(st.pending(tw)) == 3
    st.append("e1", [{"tweet_id": "1", "x": 1}, ReaderOutput("2")])
    assert st.done_ids("e1") == {"1", "2"}
    assert [t.tweet_id for t in st.pending(tw)] == ["3"]
    assert st.read_all(["e1", "e2"])["2"]["abstain"] is False


def test_resume_after_truncated_line(tmp_path):
    st = store.StageStore("reader", root=tmp_path)
    st.append("e1", [{"tweet_id": "1"}])
    with open(st.path("e1"), "a") as fh:
        fh.write('{"tweet_id": "2", "half')          # crash mid-write
    assert st.done_ids("e1") == {"1"}                 # truncated line ignored
    st.append("e1", [{"tweet_id": "2"}])              # tail repaired, then appended
    assert st.done_ids("e1") == {"1", "2"}
    assert len(st.read("e1")) == 2


def test_append_requires_tweet_id(tmp_path):
    with pytest.raises(ValueError):
        store.StageStore("x", root=tmp_path).append("e1", [{"no_id": 1}])
