"""MSTNet (Wei et al., 2025) for DR - multi-scale spatial-aware transformer with
multiple-instance learning, re-implemented from the paper's description.

    dual pathway   two transformer encoders on patches of two sizes (fine: 8 px, coarse: 16 px)
    SAM            spatial-aware module: depthwise 3 x 3 convolution on the token grid in every
                   block, to keep the local spatial structure of the patches
    MIL            gated-attention multiple-instance pooling (Ilse et al., 2018) of each
                   pathway's patch tokens, so that small lesion regions can dominate the bag
    cross fusion   each pathway's bag embedding attends to the other pathway's tokens; the two
                   fused vectors are concatenated and classified

Trained from scratch end to end at 96 x 96 for DR (Table 7). With the default widths the
model has about 17.9 M parameters (Table 19: 17.88 M). Widths and depths are our choice;
the published architecture details beyond the description above were not available.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAware(nn.Module):
    """Depthwise 3 x 3 conv over the token grid, added residually."""

    def __init__(self, dim: int):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 3, padding=1, groups=dim)

    def forward(self, t, hw):
        b, n, c = t.shape
        g = t.transpose(1, 2).reshape(b, c, *hw)
        return t + self.dw(g).flatten(2).transpose(1, 2)


class MSTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.sam = SpatialAware(dim)
        self.n1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=drop, batch_first=True)
        self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, t, hw):
        t = self.sam(t, hw)
        h = self.n1(t)
        t = t + self.attn(h, h, h, need_weights=False)[0]
        return t + self.mlp(self.n2(t))


class GatedMIL(nn.Module):
    """a_i = softmax_i( w^T (tanh(V h_i) * sigmoid(U h_i)) ),  bag = sum_i a_i h_i."""

    def __init__(self, dim, hidden=128):
        super().__init__()
        self.v, self.u, self.w = nn.Linear(dim, hidden), nn.Linear(dim, hidden), nn.Linear(hidden, 1)

    def forward(self, t):
        a = torch.softmax(self.w(torch.tanh(self.v(t)) * torch.sigmoid(self.u(t))), dim=1)
        return (a * t).sum(1), a.squeeze(-1)


class Pathway(nn.Module):
    def __init__(self, size, patch, dim, depth, heads):
        super().__init__()
        self.hw = (size // patch, size // patch)
        self.embed = nn.Conv2d(3, dim, patch, stride=patch)
        self.pos = nn.Parameter(nn.init.trunc_normal_(torch.empty(1, self.hw[0] * self.hw[1], dim), std=0.02))
        self.blocks = nn.ModuleList([MSTBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.mil = GatedMIL(dim)

    def forward(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        for blk in self.blocks:
            t = blk(t, self.hw)
        t = self.norm(t)
        bag, att = self.mil(t)
        return t, bag, att


class MSTNet(nn.Module):
    def __init__(self, n_classes: int = 4, size: int = 96, fine=(8, 192, 6, 4), coarse=(16, 512, 4, 8),
                 fuse_dim: int = 448):
        super().__init__()
        self.size = size
        self.fine = Pathway(size, *fine)
        self.coarse = Pathway(size, *coarse)
        self.p_fine, self.p_coarse = nn.Linear(fine[1], fuse_dim), nn.Linear(coarse[1], fuse_dim)
        self.cross_f = nn.MultiheadAttention(fuse_dim, 8, batch_first=True)   # fine bag -> coarse tokens
        self.cross_c = nn.MultiheadAttention(fuse_dim, 8, batch_first=True)   # coarse bag -> fine tokens
        self.norm = nn.LayerNorm(2 * fuse_dim)
        self.head = nn.Linear(2 * fuse_dim, n_classes)

    def forward(self, x):
        if x.shape[-1] != self.size:
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        tf, bf, _ = self.fine(x)
        tc, bc, _ = self.coarse(x)
        tf, bf, tc, bc = self.p_fine(tf), self.p_fine(bf), self.p_coarse(tc), self.p_coarse(bc)
        zf = bf + self.cross_f(bf[:, None], tc, tc, need_weights=False)[0][:, 0]
        zc = bc + self.cross_c(bc[:, None], tf, tf, need_weights=False)[0][:, 0]
        return self.head(self.norm(torch.cat([zf, zc], 1)))
