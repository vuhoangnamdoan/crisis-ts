"""D1 queries (LLM) and D2 card drafting (LLM, must cite URLs present in the source material)."""

from __future__ import annotations

import json
import re

from .. import llm
from .registry import domain_of

SCHEME_FIELDS = {
    "ticker": "id = ticker symbol (e.g. AAPL)",
    "place": "id = GeoNames code; iso2 (e.g. IT), iso2_name (Italy), admin1_name (New York), admin2_name (King County)",
    "health_topic": "no per-post ID: the series is the same for all posts (id_scheme global) or follows a place anchor",
    "index_commodity": "no per-post ID: one series per index or commodity (id_scheme global, fixed_key)",
}
_URL = re.compile(r"https?://[^\s\"'<>|\]\)]+")


def queries(ctx, card: dict, anchor_type: str, examples: list[str]) -> dict:
    payload = {"card": json.dumps(card), "anchor_type": anchor_type, "examples": ", ".join(examples[:20]) or "(none)",
               "schemes": SCHEME_FIELDS.get(anchor_type, "")}
    res = ctx.llm.call("queries", payload, llm.render("queries", **payload), llm.schema("queries"))
    return res.data or {"queries": [], "variables": []}


def url_cited(url: str, material: str) -> bool:
    """True if ``url`` (with {id}/{start}/{end}/{key} as wildcards) matches a URL in the material."""
    if not url:
        return True
    pat = re.escape(url)
    for ph in ("id", "start", "end", "key"):
        pat = pat.replace(re.escape("{" + ph + "}"), r"[^/&?]+")
    rx = re.compile("^" + pat + "$")
    return any(rx.match(u.rstrip(".,;")) for u in _URL.findall(material))


def draft(ctx, card: dict, anchor_type: str, cand: dict, page: str) -> dict:
    payload = {"card": json.dumps(card), "anchor_type": anchor_type,
               "schemes": SCHEME_FIELDS.get(anchor_type, ""), "page": page}
    res = ctx.llm.call("card", payload, llm.render("card", **payload), llm.schema("card"))
    if not res.data:
        return {"usable": False, "reason": f"invalid_output: {res.error}", "card": None}
    return res.data


def to_registry_card(raw: dict, dataset: str, anchor_type: str, cand: dict, page: str) -> dict:
    """LLM card -> registry card (adapter keys trimmed to the type; URLs checked against the material)."""
    a = dict(raw["adapter"])
    keep = {"csv": ["type", "layout", "url", "date_col", "date_format"],
            "socrata": ["type", "domain", "dataset_id", "date_col"],
            "json_rest": ["type", "url", "records_path", "date_field"]}[a["type"]]
    adapter = {k: a[k] for k in keep if a.get(k) not in ("", None)}
    if raw.get("key_env"):
        adapter["key_env"] = raw["key_env"]
    m = raw["id_match"]
    id_match = {"scheme": raw["id_scheme"], "aggregate": m["aggregate"]}
    if m["in_url"]:
        id_match["in_url"] = True
    if m["columns"]:
        id_match["columns"] = {c["field"]: c["column"] for c in m["columns"]}
    if m.get("fixed_key"):
        id_match["fixed_key"] = m["fixed_key"]
    variables = [{k: v[k] for k in ("name", "column", "url", "transform") if v.get(k)} for v in raw["variables"]]
    urls = [adapter.get("url", ""), raw.get("licence_url", ""), raw.get("docs_url", "")] + [v.get("url", "") for v in variables]
    uncited = [u for u in urls if u and not url_cited(u, page)]
    return {
        "domain": domain_of(dataset), "anchor_type": anchor_type, "origin": "discovered",
        "name": raw["name"], "description": raw["description"], "docs_url": raw["docs_url"],
        "licence": raw["licence"], "licence_url": raw["licence_url"], "access": raw["access"],
        "area": raw["area"], "coverage": {"start": raw["coverage_start"], "end": raw["coverage_end"]},
        "step": raw["step"], "publication_lag_days": raw["publication_lag_days"],
        "adapter": adapter, "id_match": id_match, "variables": variables,
        "provenance": {"dataset": dataset, "backend": cand.get("backend"), "query": cand.get("query"), "candidate_url": cand.get("url"),
                       "uncited_urls": uncited},
    }
