"""Fig. 3, CSF box - cross-spectral fusion.

The four band tokens attend to each other through two pre-norm transformer blocks
(four heads, MLP ratio two). Tested and dropped: off in the final model (preset "final"),
on in preset "full".
"""
from __future__ import annotations

from keras import layers

from .layers import PreNormBlock


class CSF(layers.Layer):
    """(b, B, dim) -> (b, B, dim)."""

    def __init__(self, dim: int, depth: int = 2, heads: int = 4, mlp_ratio: float = 2.0, **kw):
        super().__init__(**kw)
        self.blocks = [PreNormBlock(dim, heads, mlp_ratio) for _ in range(depth)]

    def call(self, z, training=False):
        for blk in self.blocks:
            z = blk(z, training=training)
        return z
