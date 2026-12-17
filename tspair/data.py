"""Load the pilot datasets into ``Post`` records (official train / val / test splits)."""

from __future__ import annotations

import csv
from datetime import datetime, timezone

import pandas as pd

from .records import Post
from .store import DATA_DIR, load_config

TWITTER_EPOCH_MS = 1288834974657


def snowflake_time(tweet_id: int | str) -> datetime:
    """Posting time of a tweet ID created after 2010-11-04: t_ms = floor(id / 2^22) + 1288834974657."""
    ms = (int(tweet_id) >> 22) + TWITTER_EPOCH_MS
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc)


def _read(cfg: dict, split: str) -> pd.DataFrame:
    path = DATA_DIR / cfg["files"][split]
    if cfg["format"] == "csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    header = cfg.get("header", {}).get(split, True)
    return pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, dtype=str, keep_default_na=False,
                       header=0 if header else None, names=None if header else cfg["columns"])


def load(dataset: str, splits=("train", "val", "test")) -> list[Post]:
    cfg = load_config("datasets.yaml")[dataset]
    out = []
    for split in splits:
        df = _read(cfg, split)
        for r in df.to_dict("records"):
            tcfg = cfg["time"]
            if "snowflake_col" in tcfg:
                t = snowflake_time(r[tcfg["snowflake_col"]]).isoformat(timespec="milliseconds")
            else:
                t = str(r[tcfg["col"]])[:10]
            given = [{"type": g["type"], "text": str(r[g["col"]]).strip(), "source": "metadata"}
                     for g in cfg.get("given_anchors", []) if str(r[g["col"]]).strip()]
            out.append(Post(post_id=str(r[cfg["id_col"]]), dataset=dataset, split=split,
                            text=str(r[cfg["text_col"]]), t_post=t, t_res=tcfg["resolution"],
                            label=str(r[cfg["label_col"]]), given_anchors=given))
    return out


def post_date(p: Post) -> str:
    """UTC calendar date of the post (YYYY-MM-DD)."""
    return p.t_post[:10]


def dataset_card(dataset: str, posts: list[Post] | None = None) -> dict:
    """What discovery and selection may see: domain, description, language, time span. Never labels."""
    cfg = load_config("datasets.yaml")[dataset]
    posts = posts if posts is not None else load(dataset)
    dates = sorted(post_date(p) for p in posts)
    return {"dataset": dataset, "name": cfg.get("name", dataset), "domain": cfg["domain"], "description": cfg["description"],
            "language": cfg.get("language", "en"), "start": dates[0], "end": dates[-1], "n_posts": len(posts)}
