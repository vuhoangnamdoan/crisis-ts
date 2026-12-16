"""Stage 6: audit. Writes ``<run>/audit/<dataset>.md`` and ``<dataset>_manual_check.csv``.

- Availability per class: P(paired | y), with a chi-square test of pairing vs label (the shortcut check).
- Reasons for not pairing; anchors per post; abstain rate; dropped anchors by reason.
- Leak check: every window step <= cutoff (recomputed from the stored records).
- Duplicate post IDs across splits.
- Provenance: card, version, anchor id per pair (in the align records); registry version.
- Manual sample: 100 random posts with anchors, for you to mark type / quote / resolution correct.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

import pandas as pd
from scipy.stats import chi2_contingency

from ..discovery import registry as R


def run(ctx, posts, dataset: str, n_manual: int = 100, seed: int = 0) -> dict:
    anc = ctx.store("anchors").read_map(dataset)
    res = ctx.store("resolve").read_map(dataset)
    al = ctx.store("align").read_map(dataset)
    out_dir = ctx.root / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"# Audit: {dataset} (run {ctx.run})", ""]
    try:
        lines.append(f"Registry version: {R.frozen(dataset)['registry_version']}")
    except FileNotFoundError:
        lines.append("Registry: not frozen")

    ids = Counter(p.post_id for p in posts)
    splits = defaultdict(set)
    for p in posts:
        splits[p.post_id].add(p.split)
    cross = [k for k, v in splits.items() if len(v) > 1]
    lines += [f"Posts: {len(posts)}; repeated IDs: {sum(v > 1 for v in ids.values())}; "
              f"IDs in more than one split: {len(cross)}", ""]

    # anchors
    n_anc = [len(anc[p.post_id]["anchors"]) for p in posts if p.post_id in anc]
    types = Counter(a["type"] for r in anc.values() for a in r["anchors"])
    drops = Counter(d["reason"] for r in anc.values() for d in r["dropped"])
    lines += ["## Anchors", f"- posts with an anchor record: {len(n_anc)} / {len(posts)}",
              f"- abstain: {sum(1 for r in anc.values() if r['abstain'])}; invalid output: "
              f"{sum(1 for r in anc.values() if not r['valid'])}",
              f"- anchors per post: mean {pd.Series(n_anc).mean():.2f}" if n_anc else "- no anchors",
              f"- by type: {dict(types.most_common())}", f"- dropped: {dict(drops)}", ""]
    levels = Counter(r["resolved"][r["primary"]].get("level") or r["resolved"][r["primary"]]["id_scheme"]
                     for r in res.values() if r["primary"] is not None)
    unres = Counter(u["reason"] for r in res.values() for u in r["unresolved"])
    lines += ["## Resolution", f"- posts with a primary anchor: {sum(r['primary'] is not None for r in res.values())}"
              f" / {len(res)}", f"- primary level: {dict(levels)}", f"- unresolved: {dict(unres.most_common())}", ""]

    # availability per class
    rows = [{"label": p.label, "paired": bool(al.get(p.post_id, {}).get("paired")), "split": p.split} for p in posts]
    df = pd.DataFrame(rows)
    tab = pd.crosstab(df.label, df.paired)
    lines += ["## Availability per class (shortcut check)", "", "| label | posts | paired | P(paired given label) |",
              "|---|---|---|---|"]
    for lab, g in df.groupby("label"):
        lines.append(f"| {lab} | {len(g)} | {int(g.paired.sum())} | {g.paired.mean():.3f} |")
    if tab.shape == (len(tab.index), 2) and len(tab.index) > 1:
        chi2, pval, _, _ = chi2_contingency(tab.values)
        lines.append(f"\nChi-square (pairing vs label): chi2 = {chi2:.2f}, p = {pval:.3g}")
    reasons = Counter(r.get("reason") or "paired" for r in al.values())
    lines += ["", f"Pairing outcome: {dict(reasons.most_common())}", ""]

    # leak check
    bad = 0
    for r in al.values():
        if r.get("paired"):
            bad += sum(1 for d in r["dates"] if d and d > r["cutoff"])
    lines += ["## Leak check", f"- window steps after the cutoff: {bad} (must be 0)", ""]

    # per card
    cards = Counter((r.get("card"), r.get("id_scheme")) for r in al.values() if r.get("paired"))
    lines += ["## Pairs per card", *[f"- {c} ({s}): {n}" for (c, s), n in cards.most_common()], ""]

    # manual sample
    rnd = random.Random(seed)
    with_anchor = [p for p in posts if p.post_id in anc and anc[p.post_id]["anchors"]]
    sample = rnd.sample(with_anchor, min(n_manual, len(with_anchor)))
    man = []
    for p in sample:
        r = res.get(p.post_id, {"resolved": [], "primary": None})
        for i, a in enumerate(anc[p.post_id]["anchors"]):
            rr = next((x for x in r["resolved"] if x["anchor_index"] == i), None)
            man.append({"post_id": p.post_id, "text": p.text, "anchor_type": a["type"], "anchor_text": a["text"],
                        "quote": a["quote"], "role": a["role"], "qualifier": a.get("qualifier", ""),
                        "source": a.get("source", ""), "resolved_id": rr["id"] if rr else "",
                        "resolved_name": rr["name"] if rr else "", "is_primary": bool(rr) and
                        r["primary"] is not None and r["resolved"][r["primary"]] is rr,
                        "type_ok": "", "quote_ok": "", "resolution_ok": "", "missed_anchor": "", "notes": ""})
    pd.DataFrame(man).to_csv(out_dir / f"{dataset}_manual_check.csv", index=False)
    lines.append(f"Manual sample: {len(sample)} posts, {len(man)} anchors -> {dataset}_manual_check.csv")
    (out_dir / f"{dataset}.md").write_text("\n".join(lines) + "\n")
    return {"report": str(out_dir / f"{dataset}.md")}
