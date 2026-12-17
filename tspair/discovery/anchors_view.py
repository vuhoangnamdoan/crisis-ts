"""Anchors of a dataset seen from a source's ID scheme (used by discovery checks and retrieval)."""

from __future__ import annotations

from collections import Counter

SCHEME_LEVEL = {"iso2": 1, "admin1": 2, "admin2": 3}


POINT_LEVELS = ("city", "admin2", "admin1")


def at_point(resolved: dict, id_match: dict | None = None) -> dict | None:
    """A place as a point source sees it: its GeoNames point, rounded to the card's grid (degrees) so nearby
    anchors share one fetch. Only point kinds in ``id_match.levels`` are used (default city, county, state)."""
    m = id_match or {}
    pt = resolved.get("point")
    if resolved.get("type") != "place" or not pt or pt.get("src") not in m.get("levels", POINT_LEVELS):
        return None
    g = float(m.get("grid", 0.25))
    lat, lon = round(pt["lat"] / g) * g, round(pt["lon"] / g) * g
    return {"id": f"{lat:.4f},{lon:.4f}", "lat": lat, "lon": lon, "point_src": pt["src"],
            "place_id": resolved["id"]}


def at_scheme(resolved: dict, scheme: str, id_match: dict | None = None) -> dict | None:
    """The anchor as a source with ``scheme`` sees it, or None if it cannot be mapped.
    A place maps up its chain (county -> state -> country), never down; scheme "point" uses its coordinates."""
    if scheme == "global":
        return {"id": "__global__"}
    if scheme == "point":
        return at_point(resolved, id_match)
    if resolved["id_scheme"] == "ticker":
        return {"id": resolved["id"]} if scheme == "ticker" else None
    if scheme not in SCHEME_LEVEL or resolved["id_scheme"] not in SCHEME_LEVEL:
        return None
    if SCHEME_LEVEL[resolved["id_scheme"]] < SCHEME_LEVEL[scheme]:
        return None
    chain = resolved.get("chain") or {}
    if not chain.get(scheme):
        return None
    keep = {k: v for k, v in chain.items() if SCHEME_LEVEL.get(k.replace("_name", ""), 0) <= SCHEME_LEVEL[scheme]}
    return {"id": chain[scheme], "chain": keep}


def frequent(resolve_records: dict, anchor_type: str, scheme: str, n: int, id_match: dict | None = None) -> list[dict]:
    """The ``n`` most frequent anchors of a type, mapped to ``scheme``."""
    cnt, rep = Counter(), {}
    for r in resolve_records.values():
        for a in r["resolved"]:
            if a["type"] != anchor_type:
                continue
            m = at_scheme(a, scheme, id_match)
            if m:
                cnt[m["id"]] += 1
                rep[m["id"]] = m
    return [rep[k] for k, _ in cnt.most_common(n)]


def names(resolve_records: dict, anchor_type: str, n: int = 20) -> list[str]:
    cnt = Counter(a["name"] for r in resolve_records.values() for a in r["resolved"] if a["type"] == anchor_type)
    return [k for k, _ in cnt.most_common(n)]
