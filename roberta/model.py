import torch
import torch.nn as nn
from transformers import AutoModel

ENCODER = "roberta-large"
D_TS = 128
DROPOUT = 0.2


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        logp_t = torch.log_softmax(logits, -1).gather(1, target[:, None]).squeeze(1)
        return (-((1 - logp_t.exp()) ** self.gamma) * logp_t).mean()


class RobertaClassifier(nn.Module):
    """RoBERTa <s> state, optionally concatenated with an MLP embedding of the TS window (early fusion).
    One linear head per task."""

    def __init__(self, num_classes, use_ts, ts_shape=(5, 11)):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(ENCODER, add_pooling_layer=False)
        d = self.encoder.config.hidden_size
        self.ts = None
        if use_ts:
            self.ts = nn.Sequential(
                nn.Flatten(),
                nn.Linear(ts_shape[0] * ts_shape[1], D_TS), nn.ReLU(), nn.Dropout(DROPOUT),
                nn.Linear(D_TS, D_TS), nn.ReLU(),
            )
            d += D_TS
        self.drop = nn.Dropout(DROPOUT)
        self.heads = nn.ModuleDict({t: nn.Linear(d, n) for t, n in num_classes.items()})

    def forward(self, input_ids, attention_mask, window):
        z = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0]
        if self.ts is not None:
            z = torch.cat([z, self.ts(window)], -1)
        z = self.drop(z)
        return {t: head(z) for t, head in self.heads.items()}
