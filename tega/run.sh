#!/usr/bin/env bash
# TEGA-ev and the total-Δ ablation, 3 seeds. Run from geoalign/: bash tega/run.sh
# The ablation reuses the cross-fitted targets of the same seed (no second cross-fitting).
set -e
for seed in 42 13 1337; do
  python -m tega.train --target ev --seed $seed
  python -m tega.train --target total --seed $seed \
    --oof outputs/tega/tega_ev_useful-urgent-humanitarian/oof_seed$seed.npz
done
