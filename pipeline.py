"""Stage registry and run context for Path 1 (normalize, reader, router, resolver, lookup, sites, weather, link).

A run is one folder ``outputs/runs/<run>/`` holding one store per stage. Each stage reads its upstream
stores, processes only the tweets it has not written yet, and appends one record per tweet. So a stopped
run resumes where it stopped, and a rerun is served from the cache.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .cache import Cache
from .llm import LLM
from .records import Tweet
from .store import StageStore, event_profiles, load_config, require_profile_fields, run_root

ORDER = ["normalize", "reader", "router", "resolver", "lookup", "sites", "weather", "link"]
DEPENDS = {
    "normalize": [],
    "reader": ["normalize"],
    "router": ["normalize", "reader"],
    "resolver": ["normalize", "reader", "router"],
    "lookup": ["normalize", "reader", "router", "resolver"],
    "sites": ["reader", "router", "resolver", "lookup"],
    "weather": ["normalize", "sites"],
    "link": ["normalize", "reader", "resolver", "lookup", "sites", "weather"],
}
LLM_STAGES = {"reader", "resolver", "lookup"}      # lookup calls the tie Resolver for ties only
PROFILE_FIELDS = {
    "normalize": ["start", "end"],
    "reader": ["countries", "start", "end"],
    "resolver": ["countries", "start", "end"],
    "lookup": ["countries", "start", "end", "bbox"],
    "sites": ["hazard", "bbox"],
}


def _date_ms(d) -> int:
    return int(datetime.strptime(str(d), "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp() * 1000)


@dataclass
class Context:
    run: str
    cache: Cache
    llm: LLM | None = None
    gazetteer: object | None = None          # tools.gazetteer.Gazetteer
    boundaries: object | None = None         # tools.boundaries.Boundaries
    weather: object | None = None            # tools.weather.ERA5
    thresholds: dict = field(default_factory=lambda: load_config("thresholds.yaml"))
    profiles: dict = field(default_factory=event_profiles)
    root: Path | None = None

    def __post_init__(self):
        self.root = self.root or run_root(self.run)

    def store(self, stage: str) -> StageStore:
        return StageStore(stage, root=self.root)

    def event_summary(self, event: str) -> str:
        p = self.profiles[event]
        return (f"{event}; hazard: {p['hazard']}; countries: {', '.join(p['countries'])}; "
                f"dates: {p['start']} to {p['end']}")

    def event_window_ms(self, event: str) -> tuple[int, int]:
        p, v = self.profiles[event], self.thresholds["input_filter"]
        day = 86_400_000
        return (_date_ms(p["start"]) - int(v["days_before"]) * day,
                _date_ms(p["end"]) + day + int(v["days_after"]) * day)


def stage_module(name: str):
    from .stages import link, lookup, normalize, reader, resolver, router, sites, weather
    return {"normalize": normalize, "reader": reader, "router": router, "resolver": resolver,
            "lookup": lookup, "sites": sites, "weather": weather, "link": link}[name]


def check_ready(ctx: Context, name: str, tweets: list[Tweet]) -> None:
    """Raise before any work if a profile field is missing or an upstream stage is incomplete."""
    events = sorted({t.event for t in tweets})
    if name in PROFILE_FIELDS:
        require_profile_fields(events, PROFILE_FIELDS[name], ctx.profiles)
    for up in DEPENDS[name]:
        st = ctx.store(up)
        missing = [t.tweet_id for t in st.pending(tweets)]
        if missing:
            raise RuntimeError(f"stage {name!r} needs {up!r} for {len(missing)} tweets "
                               f"(first: {missing[:5]}); run {up!r} first")


def run_stage(ctx: Context, name: str, tweets: list[Tweet]) -> dict:
    check_ready(ctx, name, tweets)
    return stage_module(name).run(ctx, tweets)


def run_until(ctx: Context, last: str, tweets: list[Tweet]) -> dict[str, dict]:
    out = {}
    for name in ORDER[: ORDER.index(last) + 1]:
        out[name] = run_stage(ctx, name, tweets)
    return out
