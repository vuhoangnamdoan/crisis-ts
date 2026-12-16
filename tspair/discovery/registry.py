"""D5: the registry. Cards live in ``registry/cards/<dataset>/<card_id>.yaml``.

Status flow: candidate -> checked | failed (D3) -> approved | rejected (you).
``freeze(dataset)`` writes ``registry/REGISTRY.<dataset>.lock.json`` with every approved card and its
content hash. Pairing reads only the lock file, so a run is tied to one registry version.
A card you write by hand goes in the same folder with ``origin: human``; it goes through D3 like the rest.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ..store import REGISTRY_DIR

STATUS = ("candidate", "checked", "failed", "approved", "rejected")
CONTENT_KEYS = ("name", "description", "docs_url", "licence", "licence_url", "access", "area", "coverage", "step",
                "publication_lag_days", "adapter", "id_match", "variables", "anchor_type", "dataset")


def card_dir(dataset: str) -> Path:
    d = REGISTRY_DIR / "cards" / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s[:60] or "card"


def content_hash(card: dict) -> str:
    body = {k: card.get(k) for k in CONTENT_KEYS}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:12]


def save(card: dict) -> Path:
    card.setdefault("status", "candidate")
    card["id"] = card.get("id") or slug(card["name"])
    card["version"] = content_hash(card)
    path = card_dir(card["dataset"]) / f"{card['id']}.yaml"
    i = 2
    while path.exists() and yaml.safe_load(path.read_text()).get("version") != card["version"] and \
            yaml.safe_load(path.read_text()).get("provenance", {}).get("candidate_url") != \
            card.get("provenance", {}).get("candidate_url"):
        card["id"] = f"{slug(card['name'])}_{i}"
        path = card_dir(card["dataset"]) / f"{card['id']}.yaml"
        i += 1
    path.write_text(yaml.safe_dump(card, sort_keys=False, allow_unicode=True, width=110))
    return path


def load_all(dataset: str) -> list[dict]:
    return [yaml.safe_load(p.read_text()) for p in sorted(card_dir(dataset).glob("*.yaml"))]


def load(dataset: str, card_id: str) -> dict:
    return yaml.safe_load((card_dir(dataset) / f"{card_id}.yaml").read_text())


def set_status(dataset: str, card_id: str, status: str, note: str = "") -> dict:
    assert status in STATUS
    card = load(dataset, card_id)
    if status == "approved" and card.get("status") not in ("checked", "approved"):
        raise ValueError(f"{card_id} has status {card.get('status')!r}: only checked cards can be approved "
                         "(fix the card and run the checks again)")
    card["status"] = status
    card.setdefault("review", []).append({"status": status, "note": note,
                                          "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    card["version"] = content_hash(card)
    (card_dir(dataset) / f"{card_id}.yaml").write_text(yaml.safe_dump(card, sort_keys=False, allow_unicode=True, width=110))
    return card


def freeze(dataset: str) -> Path:
    approved = [c for c in load_all(dataset) if c.get("status") == "approved"]
    for c in approved:
        if c["version"] != content_hash(c):
            raise ValueError(f"{c['id']} was edited after its checks: run the checks and approve it again")
    lock = {"dataset": dataset, "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cards": {c["id"]: c for c in approved}}
    lock["registry_version"] = hashlib.sha256(json.dumps(
        {k: v["version"] for k, v in lock["cards"].items()}, sort_keys=True).encode()).hexdigest()[:12]
    path = REGISTRY_DIR / f"REGISTRY.{dataset}.lock.json"
    path.write_text(json.dumps(lock, indent=1, default=str))
    return path


def frozen(dataset: str) -> dict:
    path = REGISTRY_DIR / f"REGISTRY.{dataset}.lock.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: approve cards and run `registry freeze {dataset}` first")
    return json.loads(path.read_text())


def recall(dataset: str, known: list[dict]) -> dict:
    """Share of the known sources (url substrings) that discovery found as candidates and as checked cards."""
    cards = load_all(dataset)
    found = lambda c, k: any(s in (c.get("provenance", {}).get("candidate_url") or "") + " " +
                             (c.get("adapter", {}).get("url") or "") for s in k["match"])
    rows = []
    for k in known:
        hits = [c for c in cards if c.get("origin") == "discovered" and found(c, k)]
        rows.append({"known": k["name"], "found": bool(hits),
                     "checked": any(c.get("status") in ("checked", "approved") for c in hits)})
    n = len(rows) or 1
    return {"rows": rows, "recall_found": sum(r["found"] for r in rows) / n,
            "recall_checked": sum(r["checked"] for r in rows) / n}
