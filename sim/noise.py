"""Analog error study: the network with a noisy, narrow or clipping ADC.

Every column conversion of every tile is simulated: count of conducting cells
in a group of 16 rows, plus Gaussian error, rounded and clipped to the ADC range.
The grouping of rows is the compiler's, so clipping hits the same sums as on the chip.
"""
import numpy as np

from compiler.codegen import Compiler

_POOL = np.random.default_rng(1).standard_normal(1 << 23).astype(np.float32)


class Analog:
    """Pass as `conv` to reference.run."""

    def __init__(self, sigma=0.0, adc_bits=5, seed=0):
        self.sigma, self.top = sigma, 2 ** adc_bits - 1
        self.rng, self.hist = np.random.default_rng(seed), np.zeros(17, np.int64)

    def __call__(self, node, v, nonneg):
        w = node.a["w"]
        oc, kh, kw, ic = w.shape
        cw = -(-ic // 8)
        lead = v.shape[:-1]
        x = np.zeros((int(np.prod(lead)), kh, kw, cw * 8), np.uint8)
        x[..., :ic] = (v.reshape(-1, kh, kw, ic) & 255)
        wp = np.zeros((oc, kh, kw, cw * 8), np.int64)
        wp[..., :ic] = w
        x, wp = x.reshape(len(x), kh, -1), wp.reshape(oc, kh, -1)
        out = np.zeros((len(x), oc), np.float32)
        place = np.array([1, 2, 4, -8], np.float32)
        for k0, nk, w0, nw in Compiler.split_inputs(kh, kw * cw):
            xs = x[:, k0:k0 + nk, 8 * w0:8 * (w0 + nw)].reshape(len(x), -1)
            ws = wp[:, k0:k0 + nk, 8 * w0:8 * (w0 + nw)].reshape(oc, -1)
            for g in range(0, xs.shape[1], 16):
                cells = np.stack([(ws[:, g:g + 16] >> b) & 1 for b in range(4)], 1).reshape(oc * 4, -1).T.astype(np.float32)
                for bit in range(7 if nonneg else 8):
                    n = ((xs[:, g:g + 16] >> bit) & 1).astype(np.float32) @ cells
                    self.hist += np.bincount(n.astype(np.int64).ravel()[::7], minlength=17)
                    if self.sigma:
                        at = self.rng.integers(len(_POOL) - n.size)   # cheap: a random window of 8 M normal samples
                        n += self.sigma * _POOL[at:at + n.size].reshape(n.shape)
                        n = np.rint(n)
                    n = np.clip(n, 0, self.top)
                    out += (n.reshape(len(x), oc, 4) @ place) * (-128.0 if bit == 7 else float(1 << bit))
        return np.rint(out).astype(np.int64).reshape(*lead, oc)
