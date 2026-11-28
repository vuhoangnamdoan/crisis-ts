"""Normalizer: hand-made cases. Run from the repo root: python -m pytest geoalign/tests -q"""

from datetime import datetime, timezone

import pytest

from geoalign.stages import normalize as N
from geoalign.records import Tweet


def utc_minute(ms):
    return datetime.fromtimestamp(ms / 1000, timezone.utc).strftime("%Y-%m-%d %H:%M")


# ---- tweet time from the ID ------------------------------------------------------------------
@pytest.mark.parametrize("tweet_id, expected", [
    ("1039472780184563714", "2018-09-11 11:16"),   # Florence worked example in the design
    ("1061135278256066560", "2018-11-10 05:55"),   # California worked example in the design
    (1039398873465217024, "2018-09-11 06:22"),     # int input, created_at 06:22:57
])
def test_tweet_time_from_id(tweet_id, expected):
    assert utc_minute(N.tweet_time_ms(tweet_id)) == expected


@pytest.mark.parametrize("created_at, expected", [
    ("Tue Sep 11 06:22:57 +0000 2018", "2018-09-11 06:22"),
    ("Thu Jan 06 00:00:00 +0000 2018", "2018-01-06 00:00"),
    ("Mon May 28 18:00:00 -0400 2018", "2018-05-28 22:00"),   # offset applied
])
def test_parse_created_at(created_at, expected):
    assert utc_minute(N.parse_created_at(created_at)) == expected


# ---- abbreviations -----------------------------------------------------------------------------
@pytest.mark.parametrize("text, expected", [
    ("WRIGHTSVILLE BEACH, N.C. - A mandatory", "WRIGHTSVILLE BEACH, North Carolina - A mandatory"),
    ("Paradise, Calif. (AP)", "Paradise, California (AP)"),
    ("Charlotte, NC is wet", "Charlotte, North Carolina is wet"),
    ("Fremont, NE, was cut off", "Fremont, Nebraska, was cut off"),
    ("Washington, D.C. declares", "Washington, District of Columbia declares"),
    ("San Juan, P.R. - Power", "San Juan, Puerto Rico - Power"),
    ("Houston, TX.", "Houston, Texas."),
    ("Ellicott City, Md. flooding", "Ellicott City, Maryland flooding"),
    ("Houston, Tex. today", "Houston, Texas today"),
    ("Miss. Universe", "Miss. Universe"),             # word form needs "<word>, " before it
    ("Portland, OR is safe", "Portland, OR is safe"),   # OR is an English word: never expanded
    ("Malibu, LA area", "Malibu, LA area"),             # LA is a city alias: never expanded
    ("I live in NC", "I live in NC"),                   # postal code needs "<word>, " before it
    ("CA fires", "CA fires"),
    ("the N.C.A.A. game", "the N.C.A.A. game"),         # initials inside a longer token
])
def test_expand_abbreviations(text, expected):
    assert N.expand_abbreviations(text)[0] == expected


def test_expansions_are_logged():
    _, log = N.expand_abbreviations("Wilmington, N.C. and Myrtle Beach, SC")
    assert log == [["N.C.", "North Carolina"], ["SC", "South Carolina"]]


# ---- full cleaning -----------------------------------------------------------------------------
@pytest.mark.parametrize("raw, clean, rt", [
    ("RT @blackatgal: If you have pets", "If you have pets", "blackatgal"),
    ("Flooding now https://t.co/abc123 see", "Flooding now see", None),
    ("Food &amp; water needed", "Food & water needed", None),
    ("  too   many\n spaces ", "too many spaces", None),
    ("#HurricaneFlorence will hit", "#HurricaneFlorence will hit", None),   # hashtags kept as written
    ("#BladenCounty #Florence", "#BladenCounty #Florence", None),
    ("Great RT @x: hi", "Great RT @x: hi", None),        # RT only counts at the start
    ("RT @WCCBNewsRising Roads closed", "Roads closed", "WCCBNewsRising"),
    ("Visit www.redcross.org now", "Visit now", None),
])
def test_clean_text(raw, clean, rt):
    out, handle, _ = N.clean_text(raw)
    assert out == clean
    assert handle == rt


def test_normalize_keeps_raw_and_times():
    raw = ("WRIGHTSVILLE BEACH, N.C. - A mandatory evacuation for residents and visitors was issued "
           "Monday for Hatteras Island communities and Dare County ahead of Hurricane Florence.")
    t = Tweet(tweet_id="1039472780184563714", event="hurricane_florence_2018", hazard="Hurricane",
              text=raw, created_at="Tue Sep 11 11:16:30 +0000 2018", user_id="1", humaid_class="x")
    n = N.normalize(t)
    assert n.raw_text == raw
    assert n.clean_text.startswith("WRIGHTSVILLE BEACH, North Carolina - A mandatory")
    assert "Hatteras Island" in n.clean_text and "Dare County" in n.clean_text
    assert utc_minute(n.tweet_time_ms) == "2018-09-11 11:16"
    assert abs(n.time_diff_s) < 60


def test_time_report_flags_invented_dates():
    ok = Tweet("1039398873465217024", "e", "Hurricane", "a", "Tue Sep 11 06:22:57 +0000 2018", "1", "x")
    bad = Tweet("1039398873465217024", "e", "Hurricane", "a", "Thu Jan 06 00:00:00 +0000 2018", "1", "x")
    r = N.time_report([ok, bad])
    assert r["by_event"]["e"]["mismatch"] == 1
    assert len(r["mismatches"]) == 1
