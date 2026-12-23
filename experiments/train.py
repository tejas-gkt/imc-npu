#!/usr/bin/env python3
"""Train the two example networks on Fashion-MNIST with 4-bit weights and
8-bit activations in the loop. Needs torch and the four Fashion-MNIST files:

    python3 train.py <dir with train-images-idx3.gz ...>

Only needed to regenerate data/*.npz. Batch normalisation is folded into the
weights before the quantisation-aware epochs, so the exported network has none.
"""
import gzip
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
torch.manual_seed(0); np.random.seed(0)


def load(d):
    g = lambda n, off: np.frombuffer(gzip.open(pathlib.Path(d) / n).read(), np.uint8, offset=off)
    return (g("train-images-idx3.gz", 16).reshape(-1, 1, 28, 28), g("train-labels-idx1.gz", 8),
            g("t10k-images-idx3.gz", 16).reshape(-1, 1, 28, 28), g("t10k-labels-idx1.gz", 8))


class Q(torch.autograd.Function):                 # round with straight-through gradient
    @staticmethod
    def forward(ctx, x): return torch.round(x)
    @staticmethod
    def backward(ctx, g): return g


class Conv(nn.Module):
    def __init__(s, ic, oc, k, stride=1, pad=0):
        super().__init__()
        s.c = nn.Conv2d(ic, oc, k, stride, pad, bias=False); s.bn = nn.BatchNorm2d(oc)
        s.a = dict(stride=stride, pad=pad); s.fold = False

    def forward(s, x):
        if not s.fold: return s.bn(s.c(x))
        w = s.c.weight
        sc = w.detach().abs().amax((1, 2, 3), keepdim=True) / 7 + 1e-9
        return F.conv2d(x, torch.clamp(Q.apply(w / sc), -7, 7) * sc, s.c.bias, s.a["stride"], s.a["pad"])

    def do_fold(s):
        g = s.bn.weight / torch.sqrt(s.bn.running_var + s.bn.eps)
        s.c.weight = nn.Parameter((s.c.weight * g[:, None, None, None]).detach())
        s.c.bias = nn.Parameter((s.bn.bias - s.bn.running_mean * g).detach()); s.fold = True


class Act(nn.Module):                             # 8-bit fake quantisation, running maximum
    def __init__(s): super().__init__(); s.register_buffer("m", torch.zeros(())); s.on = False
    def forward(s, x):
        if s.training: s.m.mul_(.95).add_(.05 * x.detach().abs().max()) if s.m > 0 else s.m.fill_(x.detach().abs().max())
        if not s.on: return x
        d = s.m / 127
        return torch.clamp(Q.apply(x / d), -127, 127) * d


# Graph description shared with the compiler: (name, op, inputs, attributes)
RESNET = [("c1", "conv", ["in"], dict(ic=1, oc=16, k=3, stride=1, pad=1, relu=1)),
          ("p1", "maxpool", ["c1"], dict(k=2, stride=2)),
          ("r1a", "conv", ["p1"], dict(ic=16, oc=16, k=3, stride=1, pad=1, relu=1)),
          ("r1b", "conv", ["r1a"], dict(ic=16, oc=16, k=3, stride=1, pad=1, relu=0)),
          ("r1", "add", ["p1", "r1b"], dict(relu=1)),
          ("c2", "conv", ["r1"], dict(ic=16, oc=32, k=3, stride=2, pad=1, relu=1)),
          ("r2a", "conv", ["c2"], dict(ic=32, oc=32, k=3, stride=1, pad=1, relu=1)),
          ("r2b", "conv", ["r2a"], dict(ic=32, oc=32, k=3, stride=1, pad=1, relu=0)),
          ("r2", "add", ["c2", "r2b"], dict(relu=1)),
          ("gap", "avgpool", ["r2"], {}),
          ("fc", "conv", ["gap"], dict(ic=32, oc=10, k=1, stride=1, pad=0, relu=0))]
MLP = [("f1", "conv", ["in"], dict(ic=784, oc=64, k=1, stride=1, pad=0, relu=1)),
       ("f2", "conv", ["f1"], dict(ic=64, oc=10, k=1, stride=1, pad=0, relu=0))]


class Net(nn.Module):
    def __init__(s, g):
        super().__init__(); s.g = g
        s.m = nn.ModuleDict({n: Conv(a["ic"], a["oc"], a["k"], a["stride"], a["pad"]) for n, op, _, a in g if op == "conv"})
        s.q = nn.ModuleDict({n: Act() for n in ["in"] + [n for n, op, _, _ in g if op != "maxpool"]})

    def forward(s, x):
        t = {"in": s.q["in"](x)}
        for n, op, i, a in s.g:
            x = t[i[0]]
            if op == "conv": x = s.m[n](x)
            elif op == "add": x = x + t[i[1]]
            elif op == "maxpool": x = F.max_pool2d(x, a["k"], a["stride"])
            else: x = x.mean((2, 3), keepdim=True)
            if a.get("relu"): x = F.relu(x)
            t[n] = s.q[n](x) if op != "maxpool" else x
        return t[s.g[-1][0]].flatten(1)


def main(d):
    xtr, ytr, xte, yte = load(d)
    prep = lambda x: torch.tensor((x >> 1).astype(np.float32) / 127)      # 7-bit pixels, 0..127
    Xtr, Ytr, Xte, Yte = prep(xtr), torch.tensor(ytr).long(), prep(xte), torch.tensor(yte).long()
    for name, g, ep in (("resnet", RESNET, 8), ("mlp", MLP, 8)):
        net = Net(g); flat = name == "mlp"
        view = (lambda x: x.reshape(-1, 784, 1, 1)) if flat else (lambda x: x)

        def acc():
            net.eval()
            with torch.no_grad(): return (torch.cat([net(view(b)).argmax(1) for b in Xte.split(1000)]) == Yte).float().mean().item()

        def run(epochs, lr):
            opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, epochs * 469)
            for e in range(epochs):
                net.train()
                for idx in torch.randperm(60000)[:469 * 127].split(127):
                    x = Xtr[idx]
                    if not flat and torch.rand(()) < .5: x = x.flip(3)
                    loss = F.cross_entropy(net(view(x)), Ytr[idx], label_smoothing=.05)
                    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
                print(name, e, round(acc(), 4), flush=True)
        run(ep, 6e-3); fl = acc()
        for m in net.m.values(): m.do_fold()
        for q in net.q.values(): q.on = True
        run(4, 6e-4); qa = acc()
        out = {f"{n}.w": m.c.weight.detach().numpy().transpose(0, 2, 3, 1).astype(np.float32) for n, m in net.m.items()}
        out |= {f"{n}.b": m.c.bias.detach().numpy() for n, m in net.m.items()}
        out |= {f"{n}.max": q.m.numpy() for n, q in net.q.items()}
        out["graph"] = json.dumps(dict(nodes=g, input=[1, 1, 784] if flat else [28, 28, 1], float_acc=fl, qat_acc=qa))
        np.savez_compressed(ROOT / f"data/{name}.npz", **out)
        print(name, "float", fl, "quantised", qa)
    pick = np.random.default_rng(0).permutation(10000)[:1000]            # 1000 test images ship with the repo
    np.savez_compressed(ROOT / "data/fashion_test.npz", x=xte[pick, 0], y=yte[pick])


if __name__ == "__main__":
    main(sys.argv[1])
