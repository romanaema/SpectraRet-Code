"""MedViT V2 (Manzari et al., 2025) - hybrid CNN-transformer with KAN feed-forward layers and
dilated neighbourhood attention, re-implemented from the paper's description and trained
from scratch (no pretrained weights were available, Sec. 6.1).

    stem   four 3 x 3 convolutions, stride 4
    ECB    efficient convolution block (as in MedViT): multi-head convolutional attention
           (grouped 3 x 3 conv, one group per head) + locally-enhanced FFN (1 x 1, depthwise
           3 x 3, 1 x 1)
    LTB    local transformer block: dilated neighbourhood attention (DiNA, 7 x 7 window,
           dilation shrinking with resolution) + KAN feed-forward layer
    KAN    FastKAN-style layer: Gaussian radial basis expansion of each input on a fixed grid
           plus a SiLU base branch, followed by a linear map
    head   BatchNorm -> global average pooling -> Linear(k)

Each stage has ECB blocks followed by one LTB (stages 2-4; at stride 4 the attention is too
costly on a CPU). The defaults give about 29.6 M parameters (Table 19: 29.57 M); depths and
widths are our choice to match that size.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, k=3, s=1, groups=1, act=True):
    layers = [nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False), nn.BatchNorm2d(cout)]
    return nn.Sequential(*layers, nn.ReLU(inplace=True)) if act else nn.Sequential(*layers)


class ECB(nn.Module):
    def __init__(self, c, head_dim=32, mlp_ratio=3.0):
        super().__init__()
        self.mhca = nn.Sequential(nn.BatchNorm2d(c), conv_bn(c, c, 3, groups=max(c // head_dim, 1)),
                                  nn.Conv2d(c, c, 1))
        h = int(c * mlp_ratio)
        self.ffn = nn.Sequential(nn.BatchNorm2d(c), nn.Conv2d(c, h, 1), nn.GELU(),
                                 nn.Conv2d(h, h, 3, padding=1, groups=h), nn.GELU(), nn.Conv2d(h, c, 1))

    def forward(self, x):
        x = x + self.mhca(x)
        return x + self.ffn(x)


class KANLinear(nn.Module):
    """y = W_spline . RBF(x) + W_base . SiLU(x); RBF on a fixed grid in [-2, 2]."""

    def __init__(self, cin, cout, grid: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(cin)
        self.register_buffer("centres", torch.linspace(-2, 2, grid))
        self.inv_h = (grid - 1) / 4.0
        self.spline = nn.Linear(cin * grid, cout, bias=False)
        self.base = nn.Linear(cin, cout)

    def forward(self, x):
        r = torch.exp(-((self.norm(x)[..., None] - self.centres) * self.inv_h) ** 2)
        return self.spline(r.flatten(-2)) + self.base(F.silu(x))


class DiNA(nn.Module):
    """Dilated neighbourhood attention (Hassani & Shi, 2022): each position attends to a
    k x k window sampled with the given dilation; out-of-image neighbours are masked."""

    def __init__(self, c, heads, kernel=7, dilation=1):
        super().__init__()
        self.h, self.k, self.d = heads, kernel, dilation
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        self.scale = (c // heads) ** -0.5

    def forward(self, x):
        b, c, hh, ww = x.shape
        d = min(self.d, max(1, (min(hh, ww) - 1) // (self.k - 1)))   # window must fit the map
        pad = d * (self.k // 2)
        q, k, v = self.qkv(x).chunk(3, 1)
        unf = lambda t: F.unfold(t, self.k, dilation=d, padding=pad).view(b, self.h, c // self.h, self.k ** 2, hh * ww)
        kk, vv = unf(k), unf(v)
        valid = F.unfold(torch.ones(1, 1, hh, ww, device=x.device, dtype=x.dtype), self.k, dilation=d,
                         padding=pad).view(1, 1, self.k ** 2, hh * ww) > 0
        qq = q.view(b, self.h, c // self.h, 1, hh * ww)
        logits = (qq * kk).sum(2) * self.scale            # (b, h, k^2, HW)
        attn = logits.masked_fill(~valid, float("-inf")).softmax(2)
        out = (attn.unsqueeze(2) * vv).sum(3).reshape(b, c, hh, ww)
        return self.proj(out)


class LTB(nn.Module):
    def __init__(self, c, heads, dilation, kan_ratio=1.0, grid=4):
        super().__init__()
        self.n1 = nn.BatchNorm2d(c)
        self.attn = DiNA(c, heads, 7, dilation)
        self.n2 = nn.LayerNorm(c)
        h = int(c * kan_ratio)
        self.kan = nn.Sequential(KANLinear(c, h, grid), KANLinear(h, c, grid))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        t = x.permute(0, 2, 3, 1)
        return x + self.kan(self.n2(t)).permute(0, 3, 1, 2)


class MedViTV2(nn.Module):
    def __init__(self, n_classes: int = 4, widths=(96, 192, 384, 768), ecb_depths=(3, 3, 6, 2),
                 heads=(2, 4, 8, 16), dilations=(8, 4, 2, 1)):
        super().__init__()
        self.stem = nn.Sequential(conv_bn(3, 32, 3, 2), conv_bn(32, 32), conv_bn(32, 64), conv_bn(64, widths[0], 3, 2))
        stages, cin = [], widths[0]
        for i, (c, n) in enumerate(zip(widths, ecb_depths)):
            blocks = [] if i == 0 else [conv_bn(cin, c, 2, 2, act=False)]
            if i == 0 and cin != c:
                blocks.append(conv_bn(cin, c, 1, act=False))
            blocks += [ECB(c) for _ in range(n)]
            if i > 0:
                blocks.append(LTB(c, heads[i], dilations[i]))
            stages.append(nn.Sequential(*blocks))
            cin = c
        self.stages = nn.Sequential(*stages)
        self.norm = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, n_classes)

    def forward(self, x):
        h = self.norm(self.stages(self.stem(x)))
        return self.head(h.mean(dim=(2, 3)))
