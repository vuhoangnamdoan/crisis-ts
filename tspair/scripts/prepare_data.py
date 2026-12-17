"""Build the standard CSV files the loader reads, from the raw downloads.

    python -m tspair.scripts.prepare_data            # all datasets found under dataset/raw/
    python -m tspair.scripts.prepare_data --only caves dabiri

Input:  <repo>/dataset/raw/{CrisisLexT26, CrisisLexT6, hf_fintweets, caves, dabiri}/ (raw downloads, not in git)
Output: <repo>/dataset/pilots/<dataset>/*.csv with one row per post: id, text, label, plus dataset-specific columns.
StockEmotions and WNUT-2020 are read as downloaded and need no step here.

Choices made here (see RESEARCH_CONTEXT.md):
- CrisisLexT26 / T6 and HF financial-tweets have no official split: every row gets split "all" (decided later).
- CrisisLex event information (name, country, place description, type, start day) is kept as metadata columns;
  it is not an anchor.
- HF financial-tweets: labelled rows only; label = BULLISH / BEARISH / NEUTRAL with any "(xx%)" removed; a 10,000-row
  sample stratified by label x year (seed 0). The tickers column is kept (space-separated) as given anchors.
- CAVES: the trailing "t" of IDs is removed. Dabiri: the leading "s" is removed; the 3-class files are used; IDs
  older than Snowflake (no posting time) are dropped and counted.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone

import pandas as pd

from ..data import snowflake_time
from ..store import DATA_DIR, REPO

RAW = REPO / "dataset" / "raw"
SNOWFLAKE_START = datetime(2010, 11, 4, 12, tzinfo=timezone.utc)   # earlier decoded times = pre-Snowflake IDs


def _strip_cols(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [c.strip() for c in df.columns]
    return df


def _clean_id(s: str) -> str:
    return re.sub(r"\D", "", str(s))


def _write(df: pd.DataFrame, name: str, file: str) -> None:
    out = DATA_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / file, index=False)
    print(f"  {name}/{file}: {len(df)} rows")


def crisislext26() -> None:
    rows = []
    for ev in sorted(p for p in (RAW / "CrisisLexT26").iterdir() if p.is_dir()):
        lab = next(ev.glob("*-tweets_labeled.csv"))
        meta = json.loads(next(ev.glob("*-event_description.json")).read_text())
        df = _strip_cols(pd.read_csv(lab, dtype=str, keep_default_na=False))
        loc, cat, t = meta.get("location") or {}, meta.get("categorization") or {}, meta.get("time") or {}
        for r in df.to_dict("records"):
            rows.append({"id": _clean_id(r["Tweet ID"]), "text": r["Tweet Text"], "label": r["Informativeness"].strip(),
                         "info_type": r["Information Type"].strip(), "info_source": r["Information Source"].strip(),
                         "event": ev.name, "event_name": meta.get("name", ""), "event_country": loc.get("country", ""),
                         "event_location": loc.get("location_description", ""), "event_type": cat.get("type", ""),
                         "event_start": t.get("start_day", "")})
    _write(pd.DataFrame(rows), "crisislext26", "all.csv")


def crisislext6() -> None:
    rows = []
    for ev in sorted(p for p in (RAW / "CrisisLexT6").iterdir() if p.is_dir()):
        df = _strip_cols(pd.read_csv(next(ev.glob("*.csv")), dtype=str, keep_default_na=False))
        for r in df.to_dict("records"):
            rows.append({"id": _clean_id(r["tweet id"]), "text": r["tweet"], "label": r["label"].strip(), "event": ev.name})
    _write(pd.DataFrame(rows), "crisislext6", "all.csv")


def hf_fintweets(n: int = 10_000, seed: int = 0) -> None:
    df = pd.read_parquet(RAW / "hf_fintweets" / "train.parquet",
                         columns=["tweet_id", "created_at", "text", "tickers", "sentiment_label"])
    df = df[df["sentiment_label"].fillna("").str.strip() != ""].copy()
    df["label"] = df["sentiment_label"].str.extract(r"^(BULLISH|BEARISH|NEUTRAL)", expand=False)
    df = df[df["label"].notna()].drop_duplicates("tweet_id")
    df["year"] = df["created_at"].dt.year
    frac = n / len(df)
    parts = [g.sample(n=max(1, round(len(g) * frac)), random_state=seed) for _, g in df.groupby(["label", "year"])]
    s = pd.concat(parts).sample(frac=1, random_state=seed)
    out = pd.DataFrame({"id": s["tweet_id"].astype(str), "text": s["text"], "label": s["label"],
                        "created_at": s["created_at"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3] + "+00:00",
                        "tickers": s["tickers"].map(lambda t: " ".join(map(str, t)) if t is not None else "")})
    print(f"  hf_fintweets: {len(df)} labelled rows -> sample of {len(out)}")
    _write(out, "hf_fintweets", "all.csv")


def caves() -> None:
    for split, file in [("train", "train.csv"), ("val", "val.csv"), ("test", "test.csv")]:
        df = pd.read_csv(RAW / "caves" / file, dtype=str, keep_default_na=False)
        _write(pd.DataFrame({"id": df["ID"].map(_clean_id), "text": df["text"], "label": df["labels"]}), "caves", file)


def dabiri() -> None:
    for split, file in [("train", "1_TrainingSet_3Class.csv"), ("test", "1_TestSet_3Class.csv")]:
        df = pd.read_csv(RAW / "dabiri" / file, header=None, names=["label", "id", "text"], dtype=str,
                         keep_default_na=False)
        df["id"] = df["id"].map(_clean_id)
        ok = df["id"].map(lambda i: i != "" and snowflake_time(i) >= SNOWFLAKE_START)
        print(f"  dabiri {split}: {int((~ok).sum())} rows dropped (ID older than Snowflake: no posting time)")
        _write(df[ok][["id", "text", "label"]], "dabiri", f"{split}.csv")


BUILDERS = {"crisislext26": crisislext26, "crisislext6": crisislext6, "hf_fintweets": hf_fintweets,
            "caves": caves, "dabiri": dabiri}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(BUILDERS))
    a = ap.parse_args()
    for name in a.only or list(BUILDERS):
        print(name)
        BUILDERS[name]()


if __name__ == "__main__":
    main()
