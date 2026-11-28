"""Normalize stage (with the event-window input filter, ``in_window``): clean, consistent text for the Reader and the gazetteer, and the true tweet time.

Tweet time comes from the tweet ID (Twitter snowflake), not from ``created_at``:

    t_ms = (tweet_id >> 22) + 1288834974657

The raw text is always kept next to the clean text. Hashtags are kept as written, with the "#"
(the Reader decides whether a hashtag is a place or the storm name). Every change is logged
(``expansions``, ``rt_handle``) so later steps can trace it.
"""

from __future__ import annotations

import html
import re
from datetime import datetime

from ..records import Normalized, Tweet
from . import new_counts, pending_by_event

TWITTER_EPOCH_MS = 1288834974657

URL_RE = re.compile(r"https?://\S+|www\.\S+")
RT_RE = re.compile(r"^\s*RT\s+@(\w+):?\s*")
SPACE_RE = re.compile(r"\s+")

# AP-style abbreviations with initials and dots: unambiguous, expanded anywhere.
AP_INITIALS = {
    "N.C.": "North Carolina", "S.C.": "South Carolina", "N.Y.": "New York", "N.J.": "New Jersey",
    "N.H.": "New Hampshire", "N.M.": "New Mexico", "N.D.": "North Dakota", "S.D.": "South Dakota",
    "R.I.": "Rhode Island", "W.Va.": "West Virginia", "D.C.": "District of Columbia",
    "P.R.": "Puerto Rico",
}
# AP-style word abbreviations: ambiguous ("Miss.", "Wash.", "La."), expanded only after "<word>, ".
AP_WORDS = {
    "Ala.": "Alabama", "Ariz.": "Arizona", "Ark.": "Arkansas", "Calif.": "California",
    "Colo.": "Colorado", "Conn.": "Connecticut", "Del.": "Delaware", "Fla.": "Florida",
    "Ga.": "Georgia", "Ill.": "Illinois", "Ind.": "Indiana", "Kan.": "Kansas", "Ky.": "Kentucky",
    "La.": "Louisiana", "Md.": "Maryland", "Mass.": "Massachusetts", "Mich.": "Michigan",
    "Minn.": "Minnesota", "Miss.": "Mississippi", "Mo.": "Missouri", "Mont.": "Montana",
    "Neb.": "Nebraska", "Nev.": "Nevada", "Okla.": "Oklahoma", "Ore.": "Oregon",
    "Pa.": "Pennsylvania", "Tenn.": "Tennessee", "Tex.": "Texas", "Vt.": "Vermont",
    "Va.": "Virginia", "Wash.": "Washington", "Wis.": "Wisconsin", "Wyo.": "Wyoming",
}
# Postal codes, expanded only after "<word>, " and only when the code is not an English word or a
# common city alias (IN, OR, ME, OK, HI, OH, LA, AL, ID, DE are left alone).
POSTAL = {
    "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "FL": "Florida", "GA": "Georgia", "IA": "Iowa", "IL": "Illinois",
    "KS": "Kansas", "KY": "Kentucky", "MA": "Massachusetts", "MD": "Maryland", "MI": "Michigan",
    "MN": "Minnesota", "MO": "Missouri", "MS": "Mississippi", "MT": "Montana",
    "NC": "North Carolina", "ND": "North Dakota", "NE": "Nebraska", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NV": "Nevada", "NY": "New York", "PA": "Pennsylvania",
    "PR": "Puerto Rico", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VA": "Virginia", "VT": "Vermont",
    "WA": "Washington", "WI": "Wisconsin", "WV": "West Virginia", "WY": "Wyoming",
}

_INITIALS_RE = re.compile(
    r"(?<![A-Za-z.])(" + "|".join(re.escape(k) for k in sorted(AP_INITIALS, key=len, reverse=True)) + r")(?![A-Za-z])")
_WORDS_RE = re.compile(
    r"(?<=\w, )(" + "|".join(re.escape(k) for k in sorted(AP_WORDS, key=len, reverse=True)) + r")(?![A-Za-z])")
_POSTAL_RE = re.compile(r"(?<=\w, )(" + "|".join(POSTAL) + r")(?![A-Za-z])")


def tweet_time_ms(tweet_id: str | int) -> int:
    """UTC epoch milliseconds encoded in a tweet ID."""
    return (int(tweet_id) >> 22) + TWITTER_EPOCH_MS


def parse_created_at(created_at: str) -> int:
    """'Tue Sep 11 06:22:57 +0000 2018' -> UTC epoch milliseconds."""
    return int(datetime.strptime(created_at, "%a %b %d %H:%M:%S %z %Y").timestamp() * 1000)


def expand_abbreviations(text: str) -> tuple[str, list[list[str]]]:
    """Expand US state abbreviations. Returns the new text and ``[[original, replacement], ...]``."""
    log: list[list[str]] = []

    def sub(table):
        def repl(m):
            log.append([m.group(1), table[m.group(1)]])
            return table[m.group(1)]
        return repl

    text = _INITIALS_RE.sub(sub(AP_INITIALS), text)
    text = _WORDS_RE.sub(sub(AP_WORDS), text)
    text = _POSTAL_RE.sub(sub(POSTAL), text)
    return text, log


def clean_text(raw: str) -> tuple[str, str | None, list[list[str]]]:
    """Return ``(clean, rt_handle, expansions)``."""
    text = html.unescape(raw)
    rt_handle = None
    m = RT_RE.match(text)
    if m:
        rt_handle = m.group(1)
        text = text[m.end():]
    text = URL_RE.sub(" ", text)

    text, expansions = expand_abbreviations(text)
    text = SPACE_RE.sub(" ", text).strip()
    return text, rt_handle, expansions


def normalize(tweet: Tweet) -> Normalized:
    clean, rt_handle, expansions = clean_text(tweet.text)
    t_id = tweet_time_ms(tweet.tweet_id)
    t_created = parse_created_at(tweet.created_at)
    return Normalized(
        tweet_id=tweet.tweet_id, raw_text=tweet.text, clean_text=clean,
        tweet_time_ms=t_id, created_at_ms=t_created, time_diff_s=(t_created - t_id) / 1000.0,
        rt_handle=rt_handle, expansions=expansions,
    )


def time_report(tweets: list[Tweet], tol_s: float = 1.0) -> dict:
    """Count tweets whose ``created_at`` differs from the ID time by more than ``tol_s`` seconds.

    created_at has 1 s resolution and the ID time has 1 ms, so differences below 1 s are expected.
    """
    by_event: dict[str, dict] = {}
    mismatches = []
    for t in tweets:
        diff = (parse_created_at(t.created_at) - tweet_time_ms(t.tweet_id)) / 1000.0
        e = by_event.setdefault(t.event, {"n": 0, "mismatch": 0, "max_abs_s": 0.0})
        e["n"] += 1
        e["max_abs_s"] = max(e["max_abs_s"], abs(diff))
        if abs(diff) > tol_s:
            e["mismatch"] += 1
            mismatches.append({"tweet_id": t.tweet_id, "event": t.event, "diff_s": diff})
    return {"by_event": by_event, "mismatches": mismatches}


def run(ctx, tweets) -> dict:
    counts = new_counts()
    store = ctx.store("normalize")
    for event, items in pending_by_event(ctx, "normalize", tweets).items():
        lo, hi = ctx.event_window_ms(event)
        for t in items:
            n = normalize(t)
            n.in_window = lo <= n.tweet_time_ms < hi
            store.append(event, [n])
            counts["written"] += 1
            counts["out_of_window"] += int(not n.in_window)
            if abs(n.time_diff_s) > 1:
                counts["created_at_differs"] += 1
    return dict(counts)
