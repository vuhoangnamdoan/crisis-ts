"""Records written by the stages (one per post, keyed by ``post_id``)."""

from __future__ import annotations

from dataclasses import dataclass, field

ANCHOR_TYPES = ["place", "ticker", "organisation", "person", "product", "index_commodity", "health_topic",
                "hazard", "event", "other"]
ROLES = ["subject", "location_of_event", "author_location", "comparison", "other"]


@dataclass
class Post:
    post_id: str
    dataset: str
    split: str
    text: str
    t_post: str              # ISO 8601, UTC; day-resolution posts are written as YYYY-MM-DD
    t_res: str               # "day" or "ms"
    label: str
    given_anchors: list = field(default_factory=list)   # [{"type", "text", "source": "metadata"}]
    meta: dict = field(default_factory=dict)            # dataset metadata kept with the post, never sent to the LLM


@dataclass
class Anchor:
    type: str
    text: str                # normalised name, e.g. "New York City", "AAPL"
    quote: str               # exact substring of the post ("" for metadata anchors)
    role: str
    qualifier: str = ""      # larger unit that locates it, e.g. "New York" for "Albany"
    source: str = "llm"      # "llm" or "metadata"


@dataclass
class AnchorOutput:
    post_id: str
    anchors: list = field(default_factory=list)          # list[Anchor] as dicts
    abstain: bool = False
    valid: bool = True
    dropped: list = field(default_factory=list)          # [{"text", "reason"}]
    model: str | None = None
    cached: bool = False


@dataclass
class Resolved:
    anchor_index: int
    type: str
    id_scheme: str           # e.g. "ticker", "iso2", "us_state", "us_county_fips"
    id: str
    name: str
    level: str = ""          # place level: country / admin1 / admin2 / city
    country: str = ""
    point: dict | None = None  # places: {"lat", "lon", "src": city | admin2 | admin1 | country} from GeoNames


@dataclass
class ResolveOutput:
    post_id: str
    resolved: list = field(default_factory=list)         # list[Resolved] as dicts
    unresolved: list = field(default_factory=list)       # [{"anchor_index", "text", "reason"}]
    primary: int | None = None                           # index into ``resolved``


@dataclass
class PairOutput:
    post_id: str
    paired: bool
    reason: str = ""                                     # reason code when not paired
    card: str = ""
    card_version: str = ""
    id_scheme: str = ""
    id: str = ""
    variables: list = field(default_factory=list)
    dates: list = field(default_factory=list)            # window step dates, oldest first
    values: list = field(default_factory=list)           # L x V, None where missing
    mask: list = field(default_factory=list)             # L x V, 1 = observed
    cutoff: str = ""                                     # s(t - lag): last step allowed
