"""Turn a trained float network (data/*.npz) into integers."""
import json

import numpy as np

from .graph import Graph, Node


def fixed_point(m, bits=16):
    """Common shift and unsigned multipliers with m ~ mult / 2**shift."""
    m = np.atleast_1d(np.asarray(m, float))
    shift = int(np.clip(np.floor(np.log2((2 ** bits - 1) / m.max())), 0, 40))
    return np.rint(m * 2.0 ** shift).astype(np.int64), shift


def load(path):
    z = np.load(path)
    g = json.loads(str(z["graph"]))
    scale, nodes = {"in": float(z["in.max"]) / 127}, []
    for name, op, inputs, a in g["nodes"]:
        si = scale[inputs[0]]
        so = scale[name] = si if op == "maxpool" else float(z[name + ".max"]) / 127
        if op == "conv":
            w = z[name + ".w"]
            sw = np.abs(w).max((1, 2, 3)) / 7 + 1e-9          # one scale per output channel
            mult, shift = fixed_point(si * sw / so)
            q = dict(w=np.clip(np.rint(w / sw[:, None, None, None]), -7, 7).astype(np.int64),
                     bias=np.rint(z[name + ".b"] / (si * sw)).astype(np.int64), mult=mult, shift=shift,
                     stride=a["stride"], pad=a["pad"], relu=a["relu"])
        elif op == "add":
            sa, sb = si, scale[inputs[1]]
            f = 127 / max(sa, sb)
            ma, mb = round(sa * f), round(sb * f)
            mult, shift = fixed_point(1 / (f * so))
            q = dict(ma=ma, mb=mb, mult=mult, shift=shift, relu=a["relu"])
        elif op == "avgpool":
            (h, w, _) = shape_of(nodes, g["input"], inputs[0])
            mult, shift = fixed_point(si / (so * h * w))
            q = dict(mult=mult, shift=shift)
        else:
            q = dict(k=a["k"], stride=a["stride"])
        nodes.append(Node(name, op, inputs, q))
    return Graph(tuple(g["input"]), nodes), g


def shape_of(nodes, inp, name):
    return Graph(tuple(inp), nodes).shapes[name]
