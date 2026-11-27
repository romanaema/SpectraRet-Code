"""AES-Net (D. Das et al., 2024) for glaucoma - adapter and enhanced self-attention guided
network, re-implemented from the paper's description.

    backbone   ImageNet ResNet-50 up to layer 3 (stride 16, 1024 channels) and a reduced
               layer 4 (stride 32, 1024 channels: two bottlenecks of width 256)
    adapter    spatial adapter: 1 x 1 reduction, 3 x 3 depthwise convolution, 1 x 1 expansion,
               added residually, after layer 3 and after layer 4
    ESAM       enhanced self-attention: multi-head self-attention over the stride-32 positions
               whose values are re-weighted by a squeeze-and-excitation channel gate, then a
               feed-forward layer
    head       global average pooling -> Linear(1024, 512) -> ReLU -> Dropout(0.3) -> Linear(k)

Trained end to end at 224 x 224 (Table 7). The defaults give about 20.8 M parameters
(Table 19: 20.81 M). The reduced layer 4 and the widths are our choice to approximate the
published size; the exact published layer configuration was not available.
"""
from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.resnet import Bottleneck


class SpatialAdapter(nn.Module):
    def __init__(self, c: int, r: int = 4):
        super().__init__()
        h = c // r
        self.body = nn.Sequential(nn.Conv2d(c, h, 1, bias=False), nn.BatchNorm2d(h), nn.GELU(),
                                  nn.Conv2d(h, h, 3, padding=1, groups=h, bias=False), nn.BatchNorm2d(h), nn.GELU(),
                                  nn.Conv2d(h, c, 1, bias=False), nn.BatchNorm2d(c))
        nn.init.zeros_(self.body[-1].weight)            # starts as the identity

    def forward(self, x):
        return x + self.body(x)


class ESAM(nn.Module):
    """Self-attention over positions, values gated per channel (SE), then an FFN."""

    def __init__(self, c: int, heads: int = 8, se_r: int = 16, ffn_ratio: float = 2.0):
        super().__init__()
        self.n1 = nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
        self.se = nn.Sequential(nn.Linear(c, c // se_r), nn.ReLU(), nn.Linear(c // se_r, c), nn.Sigmoid())
        self.n2 = nn.LayerNorm(c)
        self.ffn = nn.Sequential(nn.Linear(c, int(c * ffn_ratio)), nn.GELU(), nn.Linear(int(c * ffn_ratio), c))

    def forward(self, x):
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        g = self.se(t.mean(1))[:, None]                 # (b, 1, c) channel gate
        q = self.n1(t)
        t = t + self.attn(q, q, q * g, need_weights=False)[0]
        t = t + self.ffn(self.n2(t))
        return t.transpose(1, 2).reshape(b, c, h, w)


class AESNet(nn.Module):
    def __init__(self, n_classes: int = 4, pretrained: bool = True, l4_width: int = 256, l4_blocks: int = 2,
                 ffn_ratio: float = 1.5):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50
        r = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)
        c = 1024
        self.adapter3 = SpatialAdapter(c)
        down = nn.Sequential(nn.Conv2d(c, l4_width * 4, 1, stride=2, bias=False), nn.BatchNorm2d(l4_width * 4))
        blocks = [Bottleneck(c, l4_width, stride=2, downsample=down)]
        blocks += [Bottleneck(l4_width * 4, l4_width) for _ in range(l4_blocks - 1)]
        self.layer4 = nn.Sequential(*blocks)
        c4 = l4_width * 4
        self.adapter4 = SpatialAdapter(c4)
        self.esam = ESAM(c4, ffn_ratio=ffn_ratio)
        self.head = nn.Sequential(nn.Linear(c4, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, n_classes))

    def forward(self, x):
        h = self.adapter3(self.stem(x))
        h = self.esam(self.adapter4(self.layer4(h)))
        return self.head(F.adaptive_avg_pool2d(h, 1).flatten(1))
