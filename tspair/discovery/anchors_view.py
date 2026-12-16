"""Anchors of a dataset seen from a source's ID scheme (used by discovery checks and retrieval)."""

from __future__ import annotations

from collections import Counter

SCHEME_LEVEL = {"iso2": 1, "admin1": 2, "admin2": 3}


def at_scheme(resolved: dict, scheme: str) -> dict | None:
    """The anchor as a source with ``scheme`` sees it, or None if it cannot be mapped.
    A place maps up its chain (county -> state -> country), never down."""
    if scheme == "global":
        return {"id": "__global__"}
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


def frequent(resolve_records: dict, anchor_type: str, scheme: str, n: int) -> list[dict]:
    """The ``n`` most frequent anchors of a type, mapped to ``scheme``."""
    cnt, rep = Counter(), {}
    for r in resolve_records.values():
        for a in r["resolved"]:
            if a["type"] != anchor_type:
                continue
            m = at_scheme(a, scheme)
            if m:
                cnt[m["id"]] += 1
                rep[m["id"]] = m
    return [rep[k] for k, _ in cnt.most_common(n)]


def names(resolve_records: dict, anchor_type: str, n: int = 20) -> list[str]:
    cnt = Counter(a["name"] for r in resolve_records.values() for a in r["resolved"] if a["type"] == anchor_type)
    return [k for k, _ in cnt.most_common(n)]
