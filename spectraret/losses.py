"""Losses: masked cross-entropy (Eq. 4) for Stage 2, masked BCE + Dice for Stage 1, and the
development terms (CORAL, routing entropy, faithfulness)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import Config
from .dsr import routing_entropy
from .heads import coral_loss


def masked_ce(logits_list, y, mask):
    """Cross-entropy averaged over the labelled (image, disease) pairs; mask (b, D) bool."""
    total, n = 0.0, 0
    for d, lg in enumerate(logits_list):
        m = mask[:, d]
        if m.any():
            total = total + F.cross_entropy(lg[m], y[m, d], reduction="sum")
            n += int(m.sum())
    return total / max(n, 1)


def masked_coral(model, embedding, y, mask):
    """CORAL loss averaged over the labelled (image, disease) pairs."""
    total, n = 0.0, 0
    for d, head in enumerate(model.heads):
        m = mask[:, d]
        if m.any():
            total = total + coral_loss(head.cumulative_logits(embedding[m, d]), y[m, d]).sum()
            n += int(m.sum())
    return total / max(n, 1)


def faithfulness_loss(model, out, top_k: int = 2):
    """Implemented but never activated in the paper (Sec. 5.6), because it needs a
    non-uniform router. The prediction from the evidence re-formed with only the top-k
    routed bands of each disease should match the full prediction:
        L = mean_d KL( p_d(e_d) || p_d(e_d^top-k) ).
    (The paper does not give the formula; this is our implementation of its stated aim.)"""
    w, z = out.routing, out.tokens                      # (b, D, B), (b, B, dim)
    keep = torch.zeros_like(w).scatter_(-1, w.topk(top_k, -1).indices, 1.0)
    w_top = w * keep
    w_top = w_top / w_top.sum(-1, keepdim=True).clamp_min(1e-8)
    e_top = torch.einsum("bdk,bkc->bdc", w_top, z)
    loss = 0.0
    for d, head in enumerate(model.heads):
        p_full = F.log_softmax(out.logits[d], 1)
        p_top = F.log_softmax(head(e_top[:, d]), 1)
        loss = loss + F.kl_div(p_top, p_full, log_target=True, reduction="batchmean")
    return loss / len(model.heads)


def spectraret_loss(out, y, mask, cfg: Config, model=None):
    """Masked CE (or CORAL) + reconstruction check (zero up to rounding) + routing entropy
    (learned DSR) + faithfulness (learned DSR, weight 0 by default)."""
    if cfg.head == "coral":
        if model is None:
            raise ValueError("the CORAL loss needs the model (its cumulative logits)")
        loss = masked_coral(model, out.embedding, y, mask)
    else:
        loss = masked_ce(out.logits, y, mask)
    if not cfg.raw_control and cfg.lambda_recon > 0:
        loss = loss + cfg.lambda_recon * (out.segmented - out.bands.sum(1)).pow(2).mean()
    if cfg.dsr == "learned" and cfg.lambda_sparsity > 0:
        loss = loss + cfg.lambda_sparsity * routing_entropy(out.routing)
    if cfg.dsr == "learned" and cfg.lambda_faith > 0:
        if model is None:
            raise ValueError("the faithfulness loss needs the model (its heads)")
        loss = loss + cfg.lambda_faith * faithfulness_loss(model, out, cfg.faith_top_k)
    return loss


def masked_seg_loss(logits, target, sup, smooth: float = 1.0):
    """BCE + soft Dice on the annotated (image, channel) pairs only. sup (b, C) is 1 where
    channel c of image i was annotated."""
    bce, dice_loss = masked_seg_terms(logits, target, sup, smooth)
    return bce + dice_loss


def masked_seg_terms(logits, target, sup, smooth: float = 1.0):
    """(BCE, 1 - soft Dice) on the annotated (image, channel) pairs, returned separately so
    joint.py can weight them by learned uncertainty."""
    m = sup[:, :, None, None]
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(dim=(2, 3))
    bce = (bce * sup).sum() / sup.sum().clamp_min(1e-6)
    p = logits.sigmoid()
    inter = (p * target * m).sum(dim=(0, 2, 3))
    denom = ((p + target) * m).sum(dim=(0, 2, 3))
    dice = (2 * inter + smooth) / (denom + smooth)
    valid = (sup.sum(0) > 0).float()
    return bce, ((1 - dice) * valid).sum() / valid.sum().clamp_min(1e-6)
