# TEGA on the geoalign dataset (Path 1)

Implements TEGA-ev from `deep-research-output/tega` (`stage3_math/tega_math.md` §5–7, `experiment_plan.md` §3.1).

Data and split are the same as `roberta/`, so results compare with `outputs/roberta/results.txt`:
`outputs/main/CrisisTS_Eng_geoalign.csv`, test = Flood, train / dev = HumAID split of Hurricane + Wildfire,
window 20 × 8 (6-hourly ERA5), z-scored with train statistics.

| File | Role |
|---|---|
| `data.py` | CSV + event IDs, reliability features Q (level = county, tier = B, how = picked), same-event swap pool, event folds |
| `model.py` | Evidence tokens per (channel, interval 6h/12h/24h/48h/5d), null-aware grounding (null value = 0), heads p0 / p1, utility MLP and gate per task |
| `train.py` | Cross-fitting → TEGA training → test; writes `outputs/tega/<name>/seed<s>.json` and `oof_seed<s>.npz` |
| `run.sh` | TEGA-ev and the total-Δ ablation, seeds 42, 13, 1337 |

```bash
bash tega/run.sh
```

## What one run does
1. **Cross-fitting.** Training events → 5 event-grouped folds. Per fold a base model (p0 + p1, no gate) is trained on
   the other folds and scores the held-out one:
   $\Delta=\ell(p_0)-\ell(p_1)$ and $\Delta^{\text{ev}}=\tfrac15\sum_s \ell(p_1\mid \text{same-event window } s)-\ell(p_1)$.
2. **TEGA.** $\mathcal L=\mathrm{CE}(p)+0.5\,\mathrm{CE}(p_0)+0.5\,\mathrm{CE}(p_1)+\mathrm{Huber}_{1}(\hat\Delta,\Delta^{\text{oof}})+0.1\,\mathcal L_{\text{interv}}$,
   with $p=\mathrm{softmax}(z_0+g\,c)$: the text logits $z_0$ are always used and the gate scales only the weather correction $c$ ($p_1=\mathrm{softmax}(z_0+c)$); $g=\sigma(\hat\Delta)$ during training.
   $\mathcal L_{\text{interv}}$: a window from another event; push $\hat\Delta$ below 0 and keep $p$ close to $p_0$.
3. **Test.** Macro-F1 of p0 (text), p1 (grounded), soft TEGA, hard gate with η chosen on dev, harm-bounded η for
   urgent (dev HarmRate ≤ 0.05), oracle gate; the same with a window from another event; help / harm vs p0;
   mean gate, correlation of $\hat\Delta$ with test Δ, null mass.

## Departures from the spec (to revisit)
- Reliability bias $b_{ij}$ is per post (from Q), not per (token, evidence) pair: no pair-specific features exist yet.
- No resolution embedding: one resolution (6-hourly) only.
- η is tuned on dev rows of the training events, not on held-out training events (this split has none).
- Utility-MLP inputs are detached, so the utility loss does not train the encoder.
- Fusion is a gated logit residual, not the probability mixture of tega_math.md §5.5 (Lemma 4 no longer applies; g = 0 still gives exactly p0).
- Loss is cross-entropy; the roberta baseline used focal loss. p0 is the in-model text-only reference.

Cost: 6 RoBERTa-large trainings per run (5 folds + final), plus 5 × swap passes per fold.
