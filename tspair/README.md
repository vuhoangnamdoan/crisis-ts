# tspair: pair posts with time series, then test whether the series helps

Design: `RESEARCH_CONTEXT.md` §4.2–4.9 (in the CrisisTS notes folder). Datasets (`config/datasets.yaml`):
`stockemotions`, `wnut2020` (pilots), `crisislext26`, `crisislext6`, `hf_fintweets`, `caves`, `dabiri`.

Not in git (copy to the cluster by hand): `dataset/pilots/` (data), `dataset/raw/` (raw downloads) and
`raw/gazetteer.sqlite` (GeoNames; rebuild with `python -m scripts.build_gazetteer` or copy). `tspair/outputs/` is ignored too.
The five datasets after the pilots are built from `dataset/raw/` into `dataset/pilots/<dataset>/` with
`python -m tspair.scripts.prepare_data` (run once, or copy `dataset/pilots/` built here). CrisisLex and HF financial-tweets
have no official split: their posts get split `all` until the split rule is decided (the gate needs train/val/test).

## Order of a run (cluster)

Run from the repo root (`geoalign/`). Python env with `requests pyyaml jsonschema pandas numpy scipy scikit-learn torch transformers`.
vLLM serves the model named in `config/models.yaml`.

```bash
# 1-2. anchors (LLM, label-blind) and resolution
python -m tspair.scripts.run --run pilot --dataset wnut2020 --stages anchors resolve
# D. registry: cards are written by hand per domain in tspair/registry/cards/<domain>/ (main path).
#    Check every card of the dataset's domain against this dataset, review, approve, freeze:
python -m tspair.scripts.registry check wnut2020 all --run pilot
python -m tspair.scripts.registry list wnut2020
python -m tspair.scripts.registry approve wnut2020 <card_id> --note "..."
python -m tspair.scripts.registry freeze wnut2020
#    (optional, experiment only) automatic discovery adds origin: discovered cards to the same folder
python -m tspair.scripts.discover --run pilot --dataset wnut2020 --anchor-type place
# 3-6. select (card priority; the LLM orders cards only if some have no priority), retrieve, align, audit
python -m tspair.scripts.run --run pilot --dataset wnut2020 --stages select retrieve align audit --anchor-type place
# G. gate: L1 (frozen encoder + logistic regression), then L2 (RoBERTa-large fusion)
python -m tspair.scripts.gate --run pilot --dataset wnut2020 --level 1
python -m tspair.scripts.gate --run pilot --dataset wnut2020 --level 2
```

Use `--limit 50 --run smoke` on `scripts.run` for a small end-to-end run first.

## Human-in-the-loop points
1. Registry: cards live per domain (`registry/cards/finance/`, `registry/cards/health/`, ...); the dataset's
   domain comes from `config/datasets.yaml`. Checks and decisions are stored per dataset inside each card
   (`datasets.<dataset>`). Only `checked` cards can be approved; a card edited after its checks shows `stale` and must
   be checked again. `freeze` writes `registry/REGISTRY.<dataset>.lock.json`, and stages 3-6 read only that file.
   `priority` orders cards in stage 3 (1 = tried first). Retrieval tries the cards in that order and falls back to
   the next one when a fetch fails (e.g. a county missing from the county source -> its state). Cards with
   `anchor_type: global` (one series for every post) are fetched for the gate's fallback variant.
2. Manual sample: `outputs/runs/<run>/audit/<dataset>_manual_check.csv` (fill `type_ok`, `quote_ok`, `resolution_ok`).
3. Gate verdict: `outputs/gate_<dataset>_L<level>.md`.

## Outputs
- `outputs/cache.sqlite`: every LLM call and tool call (rerun = same answers).
- `outputs/runs/<run>/<stage>/<dataset>.jsonl`: one record per post per stage (append-only, resumable).
- `outputs/runs/<run>/discovery/`: every candidate source with the model's decision.
- `outputs/runs/<run>/series/<dataset>/`: fetched series snapshots + `index.json` (post -> card, key).
- `outputs/runs/<run>/audit/<dataset>.md`: availability per class (chi-square), reasons, leak check, pairs per card.
- `outputs/sources/`: whole-file downloads of sources.

## Keys
`free_key` sources read their key from the environment variable named in the card (`key_env`); keys are never
written to cards, caches or logs. Web search in discovery is off until a provider is set in
`config/discovery.yaml`.
