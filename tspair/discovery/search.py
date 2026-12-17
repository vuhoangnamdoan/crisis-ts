"""D1: search keyless data catalogues (and, if configured, one web-search API) for candidate sources.

Each backend returns candidates {backend, title, url, description, resources: [{url, format, name}]}.
Every response is cached in the tool cache, so a rerun sees the same candidates.
"""

from __future__ import annotations

import json
import os

import requests

from .adapters import USER_AGENT

TIMEOUT = 60


def _get_json(url: str, params: dict | None = None, headers: dict | None = None) -> dict:
    h = {"User-Agent": USER_AGENT, **(headers or {})}
    r = requests.get(url, params=params, headers=h, timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def ckan(q: str, n: int, base_url: str, **_) -> list[dict]:
    d = _get_json(f"{base_url.rstrip('/')}/api/3/action/package_search", {"q": q, "rows": n})
    out = []
    for r in d["result"]["results"]:
        out.append({"title": r.get("title", ""), "url": f"{base_url.rstrip('/')}/dataset/{r.get('name', '')}",
                    "description": (r.get("notes") or "")[:1500],
                    "licence": r.get("license_title", ""), "licence_url": r.get("license_url", ""),
                    "resources": [{"url": x.get("url", ""), "format": x.get("format", ""), "name": x.get("name", "")}
                                  for x in r.get("resources", [])][:15]})
    return out


def socrata(q: str, n: int, **_) -> list[dict]:
    d = _get_json("https://api.us.socrata.com/api/catalog/v1", {"q": q, "limit": n, "only": "dataset"})
    out = []
    for r in d.get("results", []):
        res, meta = r["resource"], r["metadata"]
        dom, rid = meta["domain"], res["id"]
        out.append({"title": res.get("name", ""), "url": f"https://{dom}/d/{rid}",
                    "description": (res.get("description") or "")[:1500],
                    "licence": meta.get("license", ""), "licence_url": "",
                    "socrata": {"domain": dom, "dataset_id": rid,
                                "columns": res.get("columns_field_name", [])[:60],
                                "column_types": res.get("columns_datatype", [])[:60]},
                    "resources": [{"url": f"https://{dom}/resource/{rid}.csv", "format": "CSV", "name": "SODA"}]})
    return out


def zenodo(q: str, n: int, **_) -> list[dict]:
    d = _get_json("https://zenodo.org/api/records", {"q": q, "size": n, "type": "dataset"})
    out = []
    for r in d["hits"]["hits"]:
        m = r["metadata"]
        out.append({"title": m.get("title", ""), "url": r.get("links", {}).get("self_html", ""),
                    "description": (m.get("description") or "")[:1500],
                    "licence": (m.get("license") or {}).get("id", ""), "licence_url": "",
                    "resources": [{"url": f.get("links", {}).get("self", ""), "format": f.get("key", "").rsplit(".", 1)[-1],
                                   "name": f.get("key", "")} for f in r.get("files", [])][:15]})
    return out


def github(q: str, n: int, **_) -> list[dict]:
    d = _get_json("https://api.github.com/search/repositories", {"q": q, "per_page": n, "sort": "stars"})
    out = []
    for r in d.get("items", []):
        out.append({"title": r["full_name"], "url": r["html_url"], "description": (r.get("description") or "")[:500],
                    "licence": (r.get("license") or {}).get("spdx_id", ""), "licence_url": "",
                    "github": {"full_name": r["full_name"], "default_branch": r.get("default_branch", "main")},
                    "resources": []})
    return out


def github_files(full_name: str, branch: str, words: list[str], n: int = 40) -> list[dict]:
    """CSV/TSV/JSON files of a repo, ranked by how many query words the path contains, then by depth."""
    d = _get_json(f"https://api.github.com/repos/{full_name}/git/trees/{branch}", {"recursive": "1"})
    paths = [t["path"] for t in d.get("tree", []) if t.get("type") == "blob"
             and t["path"].lower().rsplit(".", 1)[-1] in ("csv", "tsv", "json")]
    ws = [w.lower() for w in words if len(w) > 2]

    def rank(p):
        pl = p.lower().replace("_", " ").replace("-", " ")
        return (-sum(w in pl for w in ws), p.count("/"), p)
    return [{"url": f"https://raw.githubusercontent.com/{full_name}/{branch}/{p}", "format": p.rsplit(".", 1)[-1].upper(),
             "name": p} for p in sorted(paths, key=rank)[:n]]


def web(q: str, n: int, provider: str | None = None, key_env: str | None = None, **_) -> list[dict]:
    """Placeholder until a provider is chosen; returns nothing when unset."""
    if not provider:
        return []
    if not key_env or not os.environ.get(key_env):
        raise RuntimeError(f"web search provider {provider!r} needs its key in ${key_env}")
    raise NotImplementedError(f"web search provider {provider!r} is not wired yet")


BACKENDS = {"ckan": ckan, "socrata": socrata, "zenodo": zenodo, "github": github, "web": web}


def search(queries: list[str], cfg: dict, cache) -> list[dict]:
    """Run every query on every backend; dedupe by url; keep ``max_candidates``, taken round-robin over the
    (query, backend) result lists so every query and backend contributes before any list adds a second result."""
    lists, errors = [], []
    for q in queries:
        for b in cfg["backends"]:
            kind = b["type"]
            key = {"backend": b, "q": q, "n": cfg["per_query"]}
            try:
                res = cache.cached_tool("search", key, lambda: BACKENDS[kind](q, cfg["per_query"], **b))
            except Exception as exc:                         # one backend failing never stops discovery
                errors.append({"backend": b.get("name", kind), "query": q, "error": str(exc)[:200]})
                continue
            lists.append([{"backend": b.get("name", kind), "query": q, **r} for r in res if r["url"]])
    seen, out = set(), []
    for rank in range(max((len(x) for x in lists), default=0)):
        for x in lists:
            if rank < len(x) and x[rank]["url"] not in seen:
                seen.add(x[rank]["url"])
                out.append(x[rank])
    return out[: cfg["max_candidates"]], errors


def page_text(cand: dict, cache, max_chars: int) -> str:
    """Text the card-drafting model reads: catalogue metadata, plus the README for GitHub repos and the
    first lines of each CSV/TSV resource (so it can name real columns)."""
    parts = [f"Title: {cand['title']}", f"URL: {cand['url']}", f"Catalogue licence: {cand.get('licence', '')}",
             f"Description: {cand.get('description', '')}"]
    if cand.get("socrata"):
        s = cand["socrata"]
        parts.append("Columns: " + ", ".join(f"{c} ({t})" for c, t in zip(s["columns"], s["column_types"])))
    if cand.get("github"):
        g = cand["github"]
        words = cand.get("query", "").split() + ["time", "series", "daily"]
        try:
            files = cache.cached_tool("github_files", {"repo": g["full_name"], "words": words},
                                      lambda: github_files(g["full_name"], g["default_branch"], words))
        except Exception:
            files = []
        cand["resources"] = files + cand.get("resources", [])

        def readme():
            r = requests.get(f"https://raw.githubusercontent.com/{g['full_name']}/{g['default_branch']}/README.md",
                             headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT)
            return r.text if r.status_code == 200 else ""
        parts.append("README:\n" + cache.cached_tool("readme", {"repo": g["full_name"]}, readme)[:max_chars // 2])
    for res in cand.get("resources", [])[:8]:
        parts.append(f"Resource: {res.get('name', '')} | {res.get('format', '')} | {res.get('url', '')}")
        if res.get("format", "").lower() in ("csv", "tsv") and res.get("url"):
            def head(u=res["url"]):
                try:
                    with requests.get(u, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT, stream=True) as r:
                        if r.status_code >= 400:
                            return ""
                        chunk = next(r.iter_content(4096), b"")
                        return chunk.decode("utf-8", "replace").splitlines()[:3]
                except requests.RequestException:
                    return ""
            lines = cache.cached_tool("csv_head", {"url": res["url"]}, head)
            if lines:
                parts.append("  first lines: " + json.dumps(lines)[:800])
    return "\n".join(parts)[:max_chars]
