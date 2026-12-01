"""Fine-tune RoBERTa-large on the geoalign CSV: train on the other crisis types, test on HOLDOUT.

    python -m roberta.train --setting 1task --task urgent --modality text --seed 42
"""

import argparse
import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from .data import HOLDOUT, LABELS, load_splits
from .evaluate import MAIN_TASKS, predict, score
from .model import ENCODER, FocalLoss, RobertaClassifier

OUT_DIR = "outputs/roberta"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 10
PATIENCE = 3
LR_ENCODER = 2e-5
LR_HEAD = 1e-3
GAMMA = 2.0


def task_list(setting, task):
    tasks = MAIN_TASKS if setting.startswith("3task") else [task]
    return tasks + ["sudden"] if setting.endswith("sudden") else tasks


class CrisisDataset(Dataset):
    def __init__(self, split, tasks, tokenizer):
        self.ids = tokenizer(split["text"], truncation=True, max_length=MAX_LEN)["input_ids"]
        self.windows = torch.tensor(split["window"])
        self.labels = {t: torch.tensor(split["labels"][t]) for t in tasks}
        self.pad = tokenizer.pad_token_id

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        return k

    def collate(self, ks):
        n = max(len(self.ids[k]) for k in ks)
        ids = torch.full((len(ks), n), self.pad)
        mask = torch.zeros((len(ks), n), dtype=torch.long)
        for r, k in enumerate(ks):
            ids[r, : len(self.ids[k])] = torch.tensor(self.ids[k])
            mask[r, : len(self.ids[k])] = 1
        return ids, mask, self.windows[ks], {t: y[ks] for t, y in self.labels.items()}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train(args, splits, tasks, device):
    set_seed(args.seed)
    amp = device.type == "cuda"
    eval_tasks = [t for t in tasks if t != "sudden"]

    tok = AutoTokenizer.from_pretrained(ENCODER)
    sets = {k: CrisisDataset(s, tasks, tok) for k, s in splits.items()}
    loaders = {k: DataLoader(d, batch_size=BATCH_SIZE, shuffle=k == "train", collate_fn=d.collate)
               for k, d in sets.items()}

    model = RobertaClassifier({t: len(LABELS[t]) for t in tasks}, use_ts=args.modality == "multimodal",
                              ts_shape=splits["train"]["window"].shape[1:]).to(device)
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.Adam([{"params": model.encoder.parameters(), "lr": LR_ENCODER},
                            {"params": head_params, "lr": LR_HEAD}])
    loss_fn = FocalLoss(GAMMA)

    best, best_state, bad, history = -1.0, None, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for step, (ids, mask, win, labels) in enumerate(loaders["train"], 1):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = model(ids.to(device), mask.to(device), win.to(device))
            loss = sum(loss_fn(logits[t].float(), labels[t].to(device)) for t in tasks)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
            if args.max_steps and step >= args.max_steps:
                break

        dev = score(eval_tasks, *predict(model, loaders["dev"], device, amp))
        dev_mean = float(np.mean(list(dev.values())))
        history.append({"epoch": epoch, "train_loss": total / step, "dev_f1": dev})
        print(f"epoch {epoch} loss {total / step:.4f} dev F1 {dev_mean:.4f}")
        if dev_mean > best:
            best, bad = dev_mean, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    y_true, y_pred = predict(model, loaders["test"], device, amp)
    test = score(eval_tasks, y_true, y_pred)
    print("TEST F1 " + "  ".join(f"{t}={v:.4f}" for t, v in test.items()))
    return {"modality": args.modality, "setting": args.setting, "tasks": tasks, "holdout": HOLDOUT,
            "seed": args.seed, "test_f1": test, "dev_f1_best": best, "history": history,
            "sizes": {k: len(d) for k, d in sets.items()},
            "y_true": {t: y_true[t] for t in eval_tasks}, "y_pred": {t: y_pred[t] for t in eval_tasks}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setting", choices=["1task", "3task", "1task_sudden", "3task_sudden"], required=True)
    p.add_argument("--task", choices=MAIN_TASKS, default="urgent", help="main task for 1task settings")
    p.add_argument("--modality", choices=["text", "multimodal"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_steps", type=int, default=0, help="cap steps per epoch (smoke test)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks = task_list(args.setting, args.task)
    result = train(args, load_splits(), tasks, device)

    name = f"{args.modality}_{args.setting}" + ("" if args.setting.startswith("3task") else f"_{args.task}")
    os.makedirs(os.path.join(OUT_DIR, name), exist_ok=True)
    path = os.path.join(OUT_DIR, name, f"seed{args.seed}.json")
    json.dump(result, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main()
