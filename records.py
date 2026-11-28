"""Shared record types passed between pipeline stages.

Every stage reads and writes these as JSON lines. ``to_dict`` / ``from_dict`` give a lossless
round trip, and ``from_dict`` rejects unknown keys, so field names cannot drift between stages.
Shapes are lists of ``[lon, lat]`` pairs (GeoJSON order). Times are UTC epoch milliseconds.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field

LEVELS = ("local", "county", "large")    # Reader levels; config/levels.yaml says which are searched
ROLES = ("event_site", "dateline", "origin", "destination", "mention_only")
TIERS = ("A", "B")                  # A: weather at a point, B: weather over an outline
HAZARDS = ("Wildfire", "Hurricane", "Flood", "Earthquake")


@dataclass
class Tweet:
    """One corpus tweet, as loaded from the event JSONL files."""
    tweet_id: str
    event: str
    hazard: str
    text: str
    created_at: str
    user_id: str
    humaid_class: str
    location_mentions: list = field(default_factory=list)   # corpus annotations, raw dicts
    corpus_split: str = ""                                  # "train" or "dev" file of origin


@dataclass
class Normalized:
    """Normalize output. ``clean_text`` is what the Reader sees; offsets refer to it."""
    tweet_id: str
    raw_text: str
    clean_text: str
    tweet_time_ms: int                  # from the tweet ID
    created_at_ms: int                  # from the created_at field
    time_diff_s: float                  # created_at - ID time, seconds
    rt_handle: str | None = None        # account in a leading "RT @handle:"
    expansions: list = field(default_factory=list)       # [[original, replacement], ...]
    in_window: bool = True              # tweet time inside the event window (thresholds input_filter)


@dataclass
class Mention:
    text: str
    start: int
    end: int
    level: str
    role: str
    qualifier: str = ""                 # larger place that only locates this one ("South Carolina" in
                                        # "Florence, South Carolina"); text as in the tweet, "" if none


@dataclass
class ReaderOutput:
    """Reader output. Offsets are computed by code, not by the model."""
    tweet_id: str
    mentions: list[Mention] = field(default_factory=list)
    abstain: bool = False
    valid: bool = True                  # False when the model output failed the schema twice
    dropped: list = field(default_factory=list)     # [{"text", "reason"}], e.g. hallucinated_mention
    model: str | None = None
    cached: bool = False


@dataclass
class RouterOutput:
    """Split output. ``path1``: mentions for the Resolver, [{"mention_idx", "level"}];
    ``dropped``: [{"mention_idx", "reason"}]; ``tweet_reason``: set when the whole tweet leaves (out_of_window)."""
    tweet_id: str
    path1: list = field(default_factory=list)
    dropped: list = field(default_factory=list)
    tweet_reason: str | None = None


@dataclass
class Candidate:
    """One real place from the gazetteer: a lookup row."""
    id: str                             # GeoNames id
    name: str
    feature_code: str                   # "P.PPL", "A.ADM2", ...
    admin_chain: list[str]              # [country, admin1, admin2]
    match_type: str                     # exact | alternate
    population: int
    lat: float
    lon: float
    in_footprint: bool
    dist_km: float | None = None
    source: str = "geonames"
    country_code: str = ""              # ISO2


BASES = ("stated", "co_mention", "single_place", "event_knowledge")


@dataclass
class Resolution:
    """Resolver output for one mention. A kept mention carries the fields the gazetteer lookup needs.
    drop_reason is set by code (the model explains its decision in ``reason``): none (kept) | by_model |
    missing_answer | quote_not_found | kept_without_fields | admin1_country_mismatch | invalid_output."""
    mention_idx: int
    keep: bool
    drop_reason: str = "none"
    name: str = ""
    admin1: str = ""
    admin2: str = ""
    country: str = ""                   # ISO2
    basis: str = "none"                 # a BASES value when kept
    quote: str = ""                     # copied from the tweet, checked by code
    reason: str = ""


@dataclass
class ResolverOutput:
    tweet_id: str
    resolutions: list[Resolution] = field(default_factory=list)
    valid: bool = True                  # False when the model output failed the schema twice
    model: str | None = None
    cached: bool = False


@dataclass
class LookupResult:
    """Lookup output for one mention. status: not_kept | no_match | single | same_cell | tie_llm |
    tie_abstain | tie_invalid. ``rows`` holds the matching rows only when there were 2 or more."""
    mention_idx: int
    status: str
    n_rows: int = 0
    chosen: Candidate | None = None
    rows: list[Candidate] = field(default_factory=list)
    level_relaxed: bool = False
    tie_reason: str = ""
    model: str | None = None
    cached: bool = False


@dataclass
class LookupOutput:
    tweet_id: str
    results: list[LookupResult] = field(default_factory=list)


@dataclass
class Site:
    """One place that may receive weather."""
    site_id: str
    kind: str                           # place
    level: str                          # the Reader level (local | county)
    source: str                         # gazetteer
    name: str
    lat: float
    lon: float
    tier: str                           # A point | B outline, from the GeoNames feature code
    shape_ref: str | None = None        # path to the GeoJSON outline of a tier B site (weather step)
    basis: str = "none"                 # how the Resolver fixed the state (records.BASES)
    quote: str = ""                     # tweet words showing the hazard at this place
    cell: list | None = None            # ERA5 cell [i, j] of a point site; None for an outline
    mention_idxs: list[int] = field(default_factory=list)   # Reader mentions this site covers
    mentions: list[str] = field(default_factory=list)        # their texts


@dataclass
class SitesOutput:
    """Path 1 result per tweet. status: linked | dropped."""
    tweet_id: str
    status: str
    sites: list[Site] = field(default_factory=list)
    reasons: list = field(default_factory=list)       # per-site drop reasons
    tweet_reason: str | None = None


@dataclass
class WeatherWindow:
    """Weather output for one site: hourly series ending at the tweet hour."""
    site_idx: int
    site_id: str
    tier: str
    start_ms: int                       # first hour stamp
    end_ms: int                         # last hour stamp = tweet time floored to the hour
    n_hours: int
    values: dict = field(default_factory=dict)      # stored_name -> [float | None] * n_hours
    missing: dict = field(default_factory=dict)     # stored_name -> number of missing hours
    complete: bool = True


@dataclass
class WeatherOutput:
    """Weather output per tweet. status: done (sites were linked) | skipped (no linked site)."""
    tweet_id: str
    status: str
    windows: list[WeatherWindow] = field(default_factory=list)


@dataclass
class Link:
    """Link row: one (tweet, site) pair with the reason for it."""
    tweet_id: str
    site_idx: int
    event: str
    tweet_time_ms: int
    site: Site
    models: dict = field(default_factory=dict)            # stage -> model tag
    reason: str = ""
    window_start_ms: int | None = None
    window_end_ms: int | None = None


@dataclass
class LinkOutput:
    """Link output per tweet. status: linked | dropped."""
    tweet_id: str
    status: str
    links: list[Link] = field(default_factory=list)
    drop: Drop | None = None


@dataclass
class Drop:
    """A tweet that leaves the dataset, with the stage and reason code."""
    tweet_id: str
    event: str
    stage: str
    reason_code: str
    detail: str = ""


def to_dict(obj) -> dict:
    return dataclasses.asdict(obj)


def from_dict(cls, data: dict):
    """Build ``cls`` from a dict, recursing into nested dataclasses. Unknown keys raise."""
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
    hints = typing.get_type_hints(cls)
    return cls(**{k: _coerce(hints[k], v) for k, v in data.items()})


def _coerce(tp, value):
    if value is None:
        return None
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        return _coerce(args[0], value) if args else value
    if origin is list:
        args = typing.get_args(tp)
        return [_coerce(args[0], v) for v in value] if args else list(value)
    if dataclasses.is_dataclass(tp) and isinstance(value, dict):
        return from_dict(tp, value)
    return value
