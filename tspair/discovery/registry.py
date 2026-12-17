"""D5: the registry. Cards live in ``registry/cards/<domain>/<card_id>.yaml``, one folder per domain
(finance, health, crisis, traffic), so one card can serve every dataset of its domain.

A card describes a source (adapter, ID matching, variables, licence, lag). Checks and decisions are per dataset,
because coverage depends on the dataset's dates and anchors. They sit under ``datasets.<dataset>`` in the card:

    datasets:
      stockemotions: {status: checked, checked_version: 1a2b.., checked_at: .., checks: {..}, review: [..]}

Status per dataset: (none = candidate) -> checked | failed (D3) -> approved | rejected (you).
``freeze(dataset)`` writes ``registry/REGISTRY.<dataset>.lock.json`` with every card approved for that dataset,
flattened (its checks and status for that dataset only). Pairing reads only the lock file.

Cards you write (``origin: human``) are the main path. Discovered cards (``origin: discovered``) are saved in
the same folder and go through the same checks and approval.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

from ..store import REGISTRY_DIR, load_config

STATUS = ("checked", "failed", "approved", "rejected")
CONTENT_KEYS = ("domain", "anchor_type", "name", "description", "docs_url", "licence", "licence_url", "access", "area",
                "coverage", "step", "publication_lag_days", "adapter", "id_match", "variables", "priority")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def domain_of(dataset: str) -> str:
    return load_config("datasets.yaml")[dataset]["domain"]


def card_dir(domain: str) -> Path:
    d = REGISTRY_DIR / "cards" / domain
    d.mkdir(parents=True, exist_ok=True)
    return d


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s[:60] or "card"


def content_hash(card: dict) -> str:
    """Hash of what the card says about the source (not of checks or decisions)."""
    body = {k: card.get(k) for k in CONTENT_KEYS}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _dump(card: dict, path: Path) -> None:
    path.write_text(yaml.safe_dump(card, sort_keys=False, allow_unicode=True, width=110))


def save(card: dict) -> Path:
    """Write a card into its domain folder. A new discovered card whose id is taken gets a suffix."""
    card["id"] = card.get("id") or slug(card["name"])
    card["version"] = content_hash(card)
    path = card_dir(card["domain"]) / f"{card['id']}.yaml"
    if card.get("origin") == "discovered":
        i = 2
        while path.exists():
            old = yaml.safe_load(path.read_text())
            if old.get("provenance", {}).get("candidate_url") == card.get("provenance", {}).get("candidate_url"):
                break
            card["id"] = f"{slug(card['name'])}_{i}"
            path = card_dir(card["domain"]) / f"{card['id']}.yaml"
            i += 1
    _dump(card, path)
    return path


def load_all(dataset: str) -> list[dict]:
    """Every card of the dataset's domain."""
    return [yaml.safe_load(p.read_text()) for p in sorted(card_dir(domain_of(dataset)).glob("*.yaml"))]


def load(dataset: str, card_id: str) -> dict:
    return yaml.safe_load((card_dir(domain_of(dataset)) / f"{card_id}.yaml").read_text())


def entry(card: dict, dataset: str) -> dict:
    """The card's checks and decisions for one dataset ({} if never checked)."""
    return (card.get("datasets") or {}).get(dataset) or {}


def status(card: dict, dataset: str) -> str:
    e = entry(card, dataset)
    if e.get("status") in ("checked", "approved") and e.get("checked_version") != content_hash(card):
        return "stale"                     # edited after its checks: check again
    return e.get("status", "candidate")


def record_checks(card: dict, dataset: str, result: dict) -> dict:
    """Store D3 results for one dataset. A new check replaces an earlier approval (the review history stays)."""
    e = entry(card, dataset)
    card.setdefault("datasets", {})[dataset] = {
        "status": "checked" if result["passed"] else "failed",
        "checked_version": content_hash(card), "checked_at": _now(),
        "checks": result["checks"], "review": e.get("review", [])}
    return card


def set_status(dataset: str, card_id: str, new: str, note: str = "") -> dict:
    assert new in ("approved", "rejected")
    card = load(dataset, card_id)
    st = status(card, dataset)
    if new == "approved" and st not in ("checked", "approved"):
        raise ValueError(f"{card_id} has status {st!r} for {dataset}: only checked cards can be approved "
                         f"(run `registry check {dataset} {card_id}` first)")
    e = card.setdefault("datasets", {}).setdefault(dataset, {})
    e["status"] = new
    e.setdefault("review", []).append({"status": new, "note": note, "at": _now()})
    _dump(card, card_dir(card["domain"]) / f"{card_id}.yaml")
    return card


def freeze(dataset: str) -> Path:
    cards = {}
    for c in load_all(dataset):
        if entry(c, dataset).get("status") != "approved":
            continue
        if status(c, dataset) == "stale":
            raise ValueError(f"{c['id']} was edited after its checks: run the checks and approve it again")
        e = entry(c, dataset)
        flat = {k: v for k, v in c.items() if k != "datasets"}
        flat.update(dataset=dataset, version=content_hash(c), status="approved", checks=e["checks"],
                    checked_at=e.get("checked_at"), review=e.get("review", []))
        cards[c["id"]] = flat
    lock = {"dataset": dataset, "domain": domain_of(dataset), "frozen_at": _now(), "cards": cards}
    lock["registry_version"] = hashlib.sha256(json.dumps(
        {k: v["version"] for k, v in cards.items()}, sort_keys=True).encode()).hexdigest()[:12]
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
    cards = [c for c in load_all(dataset) if c.get("origin") == "discovered"]
    found = lambda c, k: any(s in (c.get("provenance", {}).get("candidate_url") or "") + " " +
                             (c.get("adapter", {}).get("url") or "") for s in k["match"])
    rows = []
    for k in known:
        hits = [c for c in cards if found(c, k)]
        rows.append({"known": k["name"], "found": bool(hits),
                     "checked": any(status(c, dataset) in ("checked", "approved") for c in hits)})
    n = len(rows) or 1
    return {"rows": rows, "recall_found": sum(r["found"] for r in rows) / n,
            "recall_checked": sum(r["checked"] for r in rows) / n}
