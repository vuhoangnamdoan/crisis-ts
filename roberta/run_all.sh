#!/usr/bin/env bash
# All settings x modalities x 3 seeds. Run from the repo root: bash roberta/run_all.sh
set -e
for seed in 42 13 1337; do
  for modality in text multimodal; do
    for setting in 1task 1task_sudden; do
      for task in useful urgent humanitarian; do
        python -m roberta.train --setting $setting --task $task --modality $modality --seed $seed
      done
    done
    for setting in 3task 3task_sudden; do
      python -m roberta.train --setting $setting --modality $modality --seed $seed
    done
  done
done
python -m roberta.evaluate
