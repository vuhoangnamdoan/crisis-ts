# RoBERTa-large baselines on the geoalign dataset

Data: `outputs/main/CrisisTS_Eng_geoalign.csv` (from `scripts/export_csv.py`; not in git, copy it by hand).
Split: test = Flood (smallest crisis type); train / dev = HumAID `split` column of Hurricane + Wildfire.
Weather window (20 × 8, 6-hourly ERA5) is z-scored per feature with train statistics.

| File | Role |
|---|---|
| `data.py` | Load CSV, labels, split, window scaling |
| `model.py` | RoBERTa-large `<s>` state, optional early fusion with MLP(flatten window), one head per task, focal loss |
| `train.py` | Fine-tune one setting; writes `outputs/roberta/<modality>_<setting>[_<task>]/seed<s>.json` |
| `evaluate.py` | Macro-F1; `python -m roberta.evaluate` writes `outputs/roberta/results.txt` |
| `run_all.sh` | Every setting × modality × seeds 42, 13, 1337 |

| `--setting` | Tasks trained |
|---|---|
| `1task` | `--task` only |
| `3task` | useful, urgent, humanitarian |
| `1task_sudden` | `--task` + sudden |
| `3task_sudden` | useful, urgent, humanitarian + sudden |

`--modality text` = text only; `--modality multimodal` = + early fusion.

```bash
bash roberta/run_all.sh
```

Fixed choices: max length 128, batch 16, 10 epochs, early stop on dev macro-F1 (patience 3; mean over main tasks
for 3-task), Adam lr 2e-5 encoder / 1e-3 heads, focal γ=2, multitask loss = unweighted sum, TS branch
flatten → 128 → 128, dropout 0.2. Macro-F1 is over all classes of the task; a class absent from the test split scores 0.
