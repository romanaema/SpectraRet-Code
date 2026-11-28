"""Fig. 3, box 4 - LSD: undecimated lifting decomposition (Eqs. 1-2).

Step k:   p_k = P_k(s_k),  d_k = s_k - p_k,  s_{k+1} = p_k + U_k(d_k),   s_0 = x
Inverse:  s_k = (s_{k+1} - U_k(d_k)) + d_k

P_k and U_k are depthwise 9x9 convolutions dilated by 2^k (1, 2, 4) with zero-padded borders.
P_k starts as the separable db4 low-pass filter with unit DC gain, U_k as zero. Each band image
f_b is the synthesis of one coefficient on its own, so sum_b f_b = x exactly. In the final model
the filters are fixed and U_k = 0, so f_b = s_{b-1} - s_b (b = 1, 2, 3) and f_4 = s_3.
Channels-last: (b, H, W, C) -> (b, B, H, W, C), B1 finest ... B4 coarsest.
"""
from __future__ import annotations

import keras
import numpy as np
import tensorflow as tf

# pywt.Wavelet("db4").dec_lo, written out so that PyWavelets is not needed
DB4_DEC_LO = (-0.010597401785069032, 0.0328830116668852, 0.030841381835560764,
              -0.18703481171909309, -0.027983769416859854, 0.6308807679298589,
              0.7148465705529157, 0.2303778133088965)


def db4_lowpass_2d(size: int = 9) -> np.ndarray:
    """Separable 2-D low-pass kernel from db4 with unit DC gain. The 8 taps sit at positions
    0..7 of the 9-tap window (off-centre, as in the paper)."""
    lo = np.asarray(DB4_DEC_LO, np.float64)
    lo = lo / lo.sum()
    k1 = np.zeros(size)
    off = (size - len(lo)) // 2
    k1[off:off + len(lo)] = lo
    k2 = np.outer(k1, k1)
    return k2 / k2.sum()


class LSD(keras.layers.Layer):
    def __init__(self, n_bands: int = 4, kernel: int = 9, learnable: bool = False, channels: int = 3, **kw):
        super().__init__(**kw)
        self.n_bands, self.kernel, self.learnable, self.channels = n_bands, kernel, learnable, channels
        self.dilations = [2 ** k for k in range(n_bands - 1)]

    def build(self, input_shape):
        init = np.repeat(db4_lowpass_2d(self.kernel)[:, :, None, None], self.channels, axis=2)
        self.predict_w = [self.add_weight(shape=init.shape, initializer=keras.initializers.Constant(init),
                                          trainable=self.learnable, name=f"predict_{k}")
                          for k in range(self.n_bands - 1)]
        self.update_w = [self.add_weight(shape=init.shape, initializer="zeros", trainable=self.learnable,
                                         name=f"update_{k}") for k in range(self.n_bands - 1)]

    def _dw(self, x, w, d):
        pad = d * (self.kernel - 1) // 2
        x = tf.pad(x, [[0, 0], [pad, pad], [pad, pad], [0, 0]])
        return tf.nn.depthwise_conv2d(x, tf.cast(w, x.dtype), [1, 1, 1, 1], "VALID", dilations=[d, d])

    def analysis(self, x):
        coeffs, s = [], x
        for p, u, d in zip(self.predict_w, self.update_w, self.dilations):
            pk = self._dw(s, p, d)
            dk = s - pk
            s = pk + self._dw(dk, u, d)
            coeffs.append(dk)
        coeffs.append(s)
        return coeffs                                   # (d_0, d_1, d_2, s_3)

    def synthesis(self, coeffs):
        s = coeffs[-1]
        for k in range(len(self.dilations) - 1, -1, -1):
            s = s - self._dw(coeffs[k], self.update_w[k], self.dilations[k]) + coeffs[k]
        return s

    def call(self, x):
        coeffs = self.analysis(x)
        if not self.learnable:
            # U = 0: telescoping pyramid, the band images are the coefficients themselves
            return tf.stack(coeffs, axis=1)
        bands = [self.synthesis([c if i == b else tf.zeros_like(c) for i, c in enumerate(coeffs)])
                 for b in range(len(coeffs))]
        return tf.stack(bands, axis=1)
