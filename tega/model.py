"""TEGA model (stage3_math/tega_math.md §5): channel-interval evidence tokens, null-aware grounding with a
zero null value, text-only head p0, grounded head p1, utility estimator and gate, per task.

    z0 = W0 h_cls (text logits, always used)      c = W1 [h_cls; r_bar] (weather correction)
    p0 = softmax(z0)                               p1 = softmax(z0 + c)
    Δ̂ = g_ψ(h_cls, r_bar, ν̄, H(A), Q, H(p0), margin(p0))      g = σ((Δ̂ − η) / τ)
    p  = softmax(z0 + g·c)       the gate scales only the correction; g = 0 gives exactly p0
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

D_Z = 256          # evidence token / attention size
D_ENC = 64         # learned slice summary
D_UTIL = 128
DROPOUT = 0.2


class EvidenceTokens(nn.Module):
    """One token per (channel c, interval k); every interval ends at the last step before the post (eq. 8-9)."""

    def __init__(self, L, C, intervals):
        super().__init__()
        self.L, self.C, self.intervals = L, C, list(intervals)
        self.enc = nn.Sequential(nn.Linear(2 * L, D_ENC), nn.ReLU(), nn.Linear(D_ENC, D_ENC), nn.ReLU())
        self.proj = nn.Linear(D_ENC + 4, D_Z)
        self.chan = nn.Embedding(C, D_Z)
        self.interval = nn.Embedding(len(self.intervals), D_Z)

    def forward(self, x):                                    # x: (B, L, C), NaN = missing
        obs = (~torch.isnan(x)).float()
        x = torch.nan_to_num(x)
        B, L, C = x.shape
        toks = []
        for k, w in enumerate(self.intervals):
            xs, ms = x[:, L - w:, :], obs[:, L - w:, :]      # (B, w, C)
            n = ms.sum(1).clamp(min=1)
            mean = (xs * ms).sum(1) / n
            mx = torch.where(ms > 0, xs, torch.full_like(xs, -1e4)).max(1).values * (ms.sum(1) > 0)
            t = torch.arange(w, device=x.device, dtype=x.dtype)[None, :, None]
            tbar = (t * ms).sum(1, keepdim=True) / n[:, None]
            var = (((t - tbar) ** 2) * ms).sum(1)
            slope = (((t - tbar) * (xs - mean[:, None])) * ms).sum(1) / var.clamp(min=1e-6) * (var > 0)
            miss = 1 - ms.mean(1)
            pad_x = F.pad(xs, (0, 0, L - w, 0)).transpose(1, 2)            # (B, C, L), zero-padded in front
            pad_m = F.pad(ms, (0, 0, L - w, 0)).transpose(1, 2)
            e = self.enc(torch.cat([pad_x * pad_m, pad_m], -1))            # (B, C, D_ENC)
            phi = torch.cat([e, torch.stack([mean, mx, slope, miss], -1)], -1)
            toks.append(self.proj(phi) + self.chan.weight[None] + self.interval.weight[k][None, None])
        return torch.stack(toks, 2).reshape(B, C * len(self.intervals), D_Z)   # (B, M, D_Z)


class Grounding(nn.Module):
    """Each text token attends over the M evidence tokens and a null token whose value is fixed at 0 (eq. 10-12).
    The reliability bias b = w_b·Q is per post here (Q has no pair-specific features yet)."""

    def __init__(self, d_text, n_q):
        super().__init__()
        self.q = nn.Linear(d_text, D_Z)
        self.k = nn.Linear(D_Z, D_Z)
        self.v = nn.Linear(D_Z, D_Z)
        self.null = nn.Parameter(torch.randn(D_Z) * 0.02)
        self.w_b = nn.Linear(n_q, 1)
        self.b_null = nn.Parameter(torch.zeros(1))
        self.pool = nn.Linear(d_text, 1)                    # attention pooling weights ω over text tokens

    def forward(self, H, text_mask, Z, Q):
        B, M, _ = Z.shape
        keys = self.k(torch.cat([Z, self.null.expand(B, 1, -1)], 1))        # (B, M+1, D_Z)
        a = self.q(H) @ keys.transpose(1, 2) / math.sqrt(D_Z)                # (B, N, M+1)
        bias = torch.cat([self.w_b(Q).expand(B, M), self.b_null.expand(B, 1)], 1)
        alpha = torch.softmax(a + bias[:, None, :], -1)
        h_tilde = alpha[..., :M] @ self.v(Z)                                # null value = 0
        nu = alpha[..., M]                                                  # (B, N)
        omega = self.pool(H).squeeze(-1).masked_fill(text_mask == 0, -1e4).softmax(-1)
        r_bar = (omega[..., None] * h_tilde).sum(1)
        nu_bar = (omega * nu).sum(1)
        ent = -(alpha * alpha.clamp(min=1e-9).log()).sum(-1)
        ent_bar = (omega * ent).sum(1) / math.log(M + 1)
        return r_bar, nu_bar, ent_bar, alpha


class TEGA(nn.Module):
    def __init__(self, encoder, num_classes, L, C, intervals, n_q, use_gate=True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder, add_pooling_layer=False)
        d = self.encoder.config.hidden_size
        self.tokens = EvidenceTokens(L, C, intervals)
        self.ground = Grounding(d, n_q)
        self.drop = nn.Dropout(DROPOUT)
        self.p0 = nn.ModuleDict({t: nn.Linear(d, n) for t, n in num_classes.items()})
        self.p1 = nn.ModuleDict({t: nn.Linear(d + D_Z, n) for t, n in num_classes.items()})
        self.use_gate = use_gate
        if use_gate:
            n_in = 64 + D_Z + 2 + n_q + 2
            self.cls_util = nn.Linear(d, 64)
            self.util = nn.ModuleDict({t: nn.Sequential(nn.Linear(n_in, D_UTIL), nn.ReLU(), nn.Dropout(DROPOUT),
                                                        nn.Linear(D_UTIL, 1)) for t in num_classes})

    def encode(self, ids, mask):
        H = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        return H, H[:, 0]

    def heads(self, H, h_cls, mask, window, Q, eta=0.0, tau=1.0):
        """Everything after the text encoder, so a swapped window reuses the same H."""
        r_bar, nu_bar, ent_bar, alpha = self.ground(H, mask, self.tokens(window), Q)
        hc, rb = self.drop(h_cls), self.drop(r_bar)
        out = {"nu_bar": nu_bar, "ent_bar": ent_bar, "alpha": alpha}
        for t in self.p0:
            z0 = self.p0[t](hc).float()
            corr = self.p1[t](torch.cat([hc, rb], -1)).float()       # correction to the text logits
            lp0 = torch.log_softmax(z0, -1)
            lp1 = torch.log_softmax(z0 + corr, -1)
            o = {"lp0": lp0, "lp1": lp1}
            if self.use_gate:
                p0 = lp0.exp()
                top2 = p0.topk(2, -1).values
                conf = torch.stack([-(p0 * lp0).sum(-1), top2[:, 0] - top2[:, 1]], -1).detach()
                feats = torch.cat([self.cls_util(h_cls.detach()), r_bar.detach(), nu_bar[:, None].detach(),
                                   ent_bar[:, None].detach(), Q, conf], -1).float()
                d_hat = self.util[t](feats).squeeze(-1)
                g = torch.sigmoid((d_hat - eta) / tau)
                o.update(d_hat=d_hat, g=g, lp=torch.log_softmax(z0 + g[:, None] * corr, -1))
            out[t] = o
        return out

    def forward(self, ids, mask, window, Q, **kw):
        H, h_cls = self.encode(ids, mask)
        return self.heads(H, h_cls, mask, window, Q, **kw), (H, h_cls)
