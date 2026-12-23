"""Integer network description: the input of the compiler back end.

Feature maps are (H, W, C) int8 with zero point 0. Node kinds:
  conv      w (oc, kh, kw, ic) in -8..7, bias, mult per output channel, shift, stride, pad, relu
  add       ma * a + mb * b, then mult and shift
  maxpool   k, stride
  avgpool   global sum, then mult and shift
A fully connected layer is a 1 x 1 convolution on a 1 x 1 map, or a convolution
whose kernel covers the whole map.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Node:
    name: str
    op: str
    inputs: list
    a: dict = field(default_factory=dict)
    shape: tuple = None


@dataclass
class Graph:
    input_shape: tuple
    nodes: list
    nonneg_input: bool = True

    def __post_init__(self):
        shapes, self.nonneg = {"in": tuple(self.input_shape)}, {"in": self.nonneg_input}
        for n in self.nodes:
            h, w, c = shapes[n.inputs[0]]
            if n.op == "conv":
                oc, kh, kw, ic = n.a["w"].shape
                if ic != c:
                    raise ValueError(f"{n.name}: expected {ic} input channels, got {c}")
                s, p = n.a["stride"], n.a["pad"]
                n.shape = ((h + 2 * p - kh) // s + 1, (w + 2 * p - kw) // s + 1, oc)
            elif n.op == "add":
                if shapes[n.inputs[1]] != (h, w, c):
                    raise ValueError(f"{n.name}: shapes differ")
                n.shape = (h, w, c)
            elif n.op == "maxpool":
                k, s = n.a["k"], n.a["stride"]
                n.shape = ((h - k) // s + 1, (w - k) // s + 1, c)
            elif n.op == "avgpool":
                n.shape = (1, 1, c)
            else:
                raise ValueError(f"unknown operator {n.op}")
            if min(n.shape) < 1:
                raise ValueError(f"{n.name}: empty output {n.shape}")
            shapes[n.name] = n.shape
            keep = n.op in ("maxpool", "avgpool") and self.nonneg[n.inputs[0]]
            self.nonneg[n.name] = bool(n.a.get("relu")) or keep
        self.shapes = shapes

    @property
    def output(self):
        return self.nodes[-1].name

    def macs(self):
        return sum(int(np.prod(n.shape[:2])) * n.a["w"].size for n in self.nodes if n.op == "conv")

    def weights(self):
        return sum(n.a["w"].size for n in self.nodes if n.op == "conv")
