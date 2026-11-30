"""Stage registry and run context for Path 1.

Stages, grouped into the 6 steps that ``scripts/run.py --stage N`` runs:
  1 normalize, reader      2 router, gazetteer      3 resolver (picks a row; LLM only where needed)
  4 sites                  5 weather (Earth Engine)  6 link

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

ORDER = ["normalize", "reader", "router", "gazetteer", "resolver", "sites", "weather", "link"]
STEPS = {1: ["normalize", "reader"], 2: ["router", "gazetteer"], 3: ["resolver"], 4: ["sites"],
         5: ["weather"], 6: ["link"]}
DEPENDS = {
    "normalize": [],
    "reader": ["normalize"],
    "router": ["normalize", "reader"],
    "gazetteer": ["reader", "router"],
    "resolver": ["normalize", "reader", "router", "gazetteer"],
    "sites": ["reader", "router", "resolver"],
    "weather": ["normalize", "sites"],
    "link": ["normalize", "reader", "resolver", "sites", "weather"],
}
LLM_STAGES = {"reader", "resolver"}
PROFILE_FIELDS = {
    "normalize": ["start", "end"],
    "reader": ["countries", "start", "end"],
    "gazetteer": ["countries", "bbox"],
    "resolver": ["countries", "start", "end", "bbox"],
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
    from .stages import gazetteer, link, normalize, reader, resolver, router, sites, weather
    return {"normalize": normalize, "reader": reader, "router": router, "gazetteer": gazetteer,
            "resolver": resolver, "sites": sites, "weather": weather, "link": link}[name]


def check_ready(ctx: Context, name: str, tweets: list[Tweet]) -> list[Tweet]:
    """The tweets every upstream stage has written. Raise before any work if a profile field is missing,
    or if an upstream stage has none of them (it was not run). Tweets missing upstream for another reason
    (vLLM gave no reply) are held back: the next run writes them upstream, then here."""
    events = sorted({t.event for t in tweets})
    if name in PROFILE_FIELDS:
        require_profile_fields(events, PROFILE_FIELDS[name], ctx.profiles)
    ready = tweets
    for up in DEPENDS[name]:
        missing = {t.tweet_id for t in ctx.store(up).pending(tweets)}
        if missing and len(missing) == len(tweets):
            raise RuntimeError(f"stage {name!r} needs {up!r} for {len(missing)} tweets "
                               f"(first: {sorted(missing)[:5]}); run {up!r} first")
        ready = [t for t in ready if t.tweet_id not in missing]
    return ready


def run_stage(ctx: Context, name: str, tweets: list[Tweet]) -> dict:
    ready = check_ready(ctx, name, tweets)
    counts = stage_module(name).run(ctx, ready)
    if len(ready) < len(tweets):
        counts["held_back"] = len(tweets) - len(ready)      # not written upstream yet: next run
    return counts


def run_until(ctx: Context, last: str, tweets: list[Tweet]) -> dict[str, dict]:
    out = {}
    for name in ORDER[: ORDER.index(last) + 1]:
        out[name] = run_stage(ctx, name, tweets)
    return out


class _Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        self.log.write(s)
        self.log.flush()

    def flush(self):
        self.stream.flush()


def log_to(path) -> None:
    """From now on, everything printed (errors included) also goes to ``path`` (appended)."""
    import sys
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    log = open(path, "a")
    sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
