"""Place levels (config/levels.yaml): which Reader levels the lookup searches, and which GeoNames codes
get weather over an outline (tier B) instead of at a point (tier A)."""

from __future__ import annotations

from fnmatch import fnmatch
from functools import lru_cache

from .store import load_config


@lru_cache(maxsize=1)
def config() -> dict:
    return load_config("levels.yaml")


def searched(level: str) -> bool:
    """True for levels the gazetteer step and Resolver handle (local, county); False for levels the split drops."""
    return level in config()["levels"]


def feature_ok(level: str, feature_code: str) -> bool:
    """``feature_code`` is "<class>.<code>", e.g. "P.PPL". True if it fits the level's codes."""
    return any(fnmatch(feature_code, p) for p in config()["levels"][level])


def auto_ok(feature_code: str) -> bool:
    """True for codes the gazetteer step may keep without the Resolver (config/levels.yaml ``auto``)."""
    return any(fnmatch(feature_code, p) for p in config()["auto"])


def tier_of_code(feature_code: str) -> str:
    """B (weather over an outline) for county, district and island rows; A (weather at a point) otherwise."""
    return "B" if feature_code in config()["outline"] else "A"


def outline_kind(feature_code: str) -> str | None:
    """admin (geoBoundaries shape) or island (OpenStreetMap shape); None for a point row."""
    if tier_of_code(feature_code) == "A":
        return None
    return "admin" if feature_code.startswith("A.") else "island"
