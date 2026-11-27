"""Fig. 3, softmax heads - DR head (4 levels), Glaucoma head (4), AMD head (3).

Each disease has a two-layer MLP softmax head on its evidence vector e_d:
Linear(256, 128) -> ReLU -> Dropout(0.3) -> Linear(128, k_d). The same head structure is
reused as the MC-dropout uncertainty head (uncertainty.py).

CORALHead (Cao et al., 2020) is the ordinal head of Sec. 5.5 that collapsed to the class
prior on the hospital sources; it is kept for that ablation (preset "coral") only.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GradingHead(nn.Sequential):
    """(b, dim) -> (b, k) logits."""

    def __init__(self, dim: int, n_classes: int, hidden: int = 128, drop: float = 0.3):
        super().__init__(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(drop), nn.Linear(hidden, n_classes))


class CORALHead(nn.Module):
    """Rank-consistent ordinal head: one shared weight vector and K-1 ordered biases,
    P(y > k) = sigmoid(w . h + b_k). forward() returns class log-probabilities, so every
    downstream use of the logits (softmax, argmax, SAM-X) works unchanged;
    cumulative_logits() is what the CORAL loss trains."""

    def __init__(self, dim: int, n_classes: int, hidden: int = 128, drop: float = 0.3):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(drop))
        self.w = nn.Linear(hidden, 1, bias=False)
        self.b = nn.Parameter(torch.zeros(n_classes - 1))

    def cumulative_logits(self, e):
        return self.w(self.body(e)) + self.b            # (b, K-1)

    def forward(self, e):
        p_gt = torch.sigmoid(self.cumulative_logits(e))  # P(y > k), k = 0..K-2
        ones, zeros = torch.ones_like(p_gt[:, :1]), torch.zeros_like(p_gt[:, :1])
        cum = torch.cat([ones, p_gt, zeros], 1)          # P(y > -1) = 1 ... P(y > K-1) = 0
        probs = (cum[:, :-1] - cum[:, 1:]).clamp_min(1e-8)
        return probs.log()


def coral_loss(cum_logits, y):
    """Sum of binary cross-entropies over the K-1 ordinal levels (y > k)."""
    k = torch.arange(cum_logits.shape[1], device=y.device)
    levels = (y[:, None] > k[None]).float()
    return F.binary_cross_entropy_with_logits(cum_logits, levels, reduction="none").sum(1)


def build_head(kind: str, dim: int, n_classes: int, hidden: int = 128, drop: float = 0.3) -> nn.Module:
    if kind == "softmax":
        return GradingHead(dim, n_classes, hidden, drop)
    if kind == "coral":
        return CORALHead(dim, n_classes, hidden, drop)
    raise ValueError(f"head must be softmax or coral, got {kind}")
