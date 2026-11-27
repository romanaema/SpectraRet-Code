"""Sec. 5.6 (iv) - compact transformer stream of the earlier model (preceded SwinECAT).

Trained from scratch on the coarse bands resized to 96 x 96: 8 x 8 patches (144 tokens),
width 128, two pre-norm transformer blocks (Vaswani et al., 2017; four heads, MLP ratio
four), learned position embedding, mean pooling and a projection to the 256-d band token.
With these settings the stream has about 0.47 M parameters, the difference between the
"+ fixed LSD" (2.69 M) and "inverted / + DSP" (3.16 M) rows of Table 19.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, dim: int, heads: int = 4, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        self.n1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, dim))

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class CompactTransformerStream(nn.Module):
    """(n, 3, H, W) band images -> (n, dim) tokens v_b(f_b)."""

    def __init__(self, dim: int = 256, size: int = 96, patch: int = 8, width: int = 128,
                 depth: int = 2, heads: int = 4, mlp_ratio: float = 4.0):
        super().__init__()
        if size % patch:
            raise ValueError("size must be a multiple of patch")
        self.size = size
        self.patch_embed = nn.Conv2d(3, width, patch, stride=patch)
        self.pos = nn.Parameter(nn.init.trunc_normal_(torch.empty(1, (size // patch) ** 2, width), std=0.02))
        self.blocks = nn.Sequential(*[Block(width, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(width, eps=1e-6)
        self.proj = nn.Linear(width, dim)

    def forward(self, x):
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        t = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos
        return self.proj(self.norm(self.blocks(t)).mean(1))
