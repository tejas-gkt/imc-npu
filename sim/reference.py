"""Reference model: runs the integer network directly with NumPy.

It knows nothing about tiles, buffers or instructions, so agreement with the
RTL checks the compiler and the hardware together.
"""
import numpy as np


def requant(ps, mult, shift, relu):
    r = (1 << (shift - 1)) if shift else 0
    return np.clip((ps * mult + r) >> shift, 0 if relu else -128, 127)


def patches(x, kh, kw, s, p):
    """(n, H, W, C) -> (n, oh, ow, kh, kw, C)"""
    x = np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))
    v = np.lib.stride_tricks.sliding_window_view(x, (kh, kw), axis=(1, 2))[:, ::s, ::s]
    return v.transpose(0, 1, 2, 4, 5, 3)


def run(g, x, conv=None):
    """x: (n, H, W, C) integers. Returns every feature map by name."""
    t = {"in": np.asarray(x, np.int64)}
    for n in g.nodes:
        a, i = n.a, t[n.inputs[0]]
        if n.op == "conv":
            oc, kh, kw, ic = a["w"].shape
            v = patches(i, kh, kw, a["stride"], a["pad"])
            v = v.reshape(*v.shape[:3], -1)
            # float64 BLAS is exact for these magnitudes and much faster than int64
            ps = (conv(n, v, g.nonneg[n.inputs[0]]) if conv else
                  np.rint(v.astype(float) @ a["w"].reshape(oc, -1).T.astype(float)).astype(np.int64))
            t[n.name] = requant(ps + a["bias"], a["mult"], a["shift"], a["relu"])
        elif n.op == "add":
            t[n.name] = requant(a["ma"] * i + a["mb"] * t[n.inputs[1]], a["mult"], a["shift"], a["relu"])
        elif n.op == "maxpool":
            t[n.name] = patches(i, a["k"], a["k"], a["stride"], 0).max((3, 4))
        else:
            t[n.name] = requant(i.sum((1, 2), keepdims=True), a["mult"], a["shift"], 0)
    return t
