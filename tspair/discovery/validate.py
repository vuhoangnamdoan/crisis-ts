"""D3: automatic checks on a drafted card. Each check gives pass / fail / skip with a note.

1. access    open passes; free_key passes only if its key_env is set; registration / paid / unknown fail.
2. citation  every URL in the card appears in the material the model read.
3. fetch     a test fetch for ``sample_anchors`` anchors inside the collection's span returns dated values.
4. coverage  share of (anchor, date) pairs of the collection that have a value (on the sampled anchors x all
             post dates), must be >= ``min_coverage``.
5. licence   a licence name is given and, if a licence URL is given, it loads.
6. lag       publication lag is stated; if not, the default is used and the check is "warn".
"""

from __future__ import annotations

import os

import pandas as pd
import requests

from .adapters import USER_AGENT, AdapterError, fetch


def check_card(card: dict, sample: list[dict], post_dates: list[str], cfg: dict, cache) -> dict:
    checks = {}
    acc = card.get("access")
    env = card.get("adapter", {}).get("key_env")
    if acc == "open":
        checks["access"] = {"result": "pass"}
    elif acc == "free_key":
        ok = bool(env and os.environ.get(env))
        checks["access"] = {"result": "pass" if ok else "fail", "note": f"needs ${env}" if not ok else ""}
    else:
        checks["access"] = {"result": "fail", "note": f"access={acc}: skipped by policy"}

    unc = card.get("provenance", {}).get("uncited_urls", [])
    checks["citation"] = {"result": "fail" if unc else "pass", "note": "; ".join(unc)}

    if checks["access"]["result"] == "fail":
        checks["fetch"] = checks["coverage"] = {"result": "skip", "note": "access failed"}
    else:
        dates = pd.to_datetime(sorted(set(post_dates)))
        cov = card.get("coverage") or {}
        dates = dates[(dates >= pd.Timestamp(str(cov.get("start") or "1900-01-01"))) &
                      (dates <= pd.Timestamp(str(cov.get("end") or "2100-01-01")))]
        if card.get("step_hours") and len(dates) > 10:        # sub-daily sources: check on 10 post dates
            dates = pd.DatetimeIndex(sorted(pd.Series(dates).sample(10, random_state=0)))
        start, end = (str(dates.min().date()), str(dates.max().date())) if len(dates) else ("", "")
        got, notes, covered, total = 0, [], 0, 0
        anchors = sample if card["id_match"]["scheme"] != "global" else [None]
        for a in anchors:
            try:
                if card.get("step_hours"):
                    df = pd.concat([fetch(card, a, str(d.date()), str(d.date()), cache) for d in dates])
                else:
                    df = fetch(card, a, start, end, cache)
                if len(df):
                    got += 1
                idx = set(df.dropna(how="all").index.normalize())
                covered += sum(d in idx for d in dates)
            except (AdapterError, KeyError, ValueError, requests.RequestException) as exc:
                notes.append(f"{(a or {}).get('id', 'global')}: {str(exc)[:150]}")
            total += len(dates)
        checks["fetch"] = {"result": "pass" if got else "fail", "note": "; ".join(notes)[:500],
                           "anchors_ok": got, "anchors_tried": len(anchors)}
        share = covered / total if total else 0.0
        checks["coverage"] = {"result": "pass" if share >= cfg["min_coverage"] else "fail", "share": round(share, 3)}

    lic_url = card.get("licence_url")
    if not card.get("licence"):
        checks["licence"] = {"result": "fail", "note": "no licence stated"}
    elif lic_url:
        try:
            r = requests.get(lic_url, headers={"User-Agent": USER_AGENT}, timeout=30)
            checks["licence"] = {"result": "pass" if r.status_code < 400 else "fail", "note": f"HTTP {r.status_code}"}
        except requests.RequestException as exc:
            checks["licence"] = {"result": "fail", "note": str(exc)[:150]}
    else:
        checks["licence"] = {"result": "pass", "note": "name only, no URL"}

    lag = card.get("publication_lag_days", -1)
    checks["lag"] = {"result": "pass"} if lag is not None and lag >= 0 else \
        {"result": "warn", "note": f"not stated; default {cfg['default_lag_days']} d used"}

    hard = ["access", "citation", "fetch", "coverage", "licence"]
    passed = all(checks[k]["result"] == "pass" for k in hard)
    return {"passed": passed, "checks": checks}
