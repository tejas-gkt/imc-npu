#!/usr/bin/env python3
"""Regenerate results/. Cycle and activity numbers come from the RTL.

    python3 run_all.py [performance] [energy] [analog]
"""
import csv
import multiprocessing as mp
import pathlib
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compiler.codegen import Options, compile_graph             # noqa: E402
from compiler.quantize import load                              # noqa: E402
from sim import reference, rtl                                  # noqa: E402
from sim.noise import Analog                                    # noqa: E402
from plotstyle import BLUE, INK, MUTED, ORANGE, plt  # noqa: E402

OUT = ROOT / "results"


def images(net):
    z = np.load(ROOT / "data/fashion_test.npz")
    x = z["x"].astype(np.int64) >> 1
    return (x.reshape(-1, 1, 1, 784) if net == "mlp" else x[..., None]), z["y"]


def write(name, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    print(f"--- {name}")
    for r in rows: print("  ".join(f"{k}={v}" for k, v in r.items()))


def measure(net, opt, **kw):
    g, _ = load(ROOT / f"data/{net}.npz")
    p = compile_graph(g, opt)
    x, _ = images(net)
    y, c = rtl.run(p, x[:1], opt.tiles, **kw)
    assert (y == reference.run(g, x[:1])[g.output]).all()
    return g, p, c[0]


def performance():
    rows = []
    for net in ("resnet", "mlp"):
        for t in (1, 2, 4, 8):
            g, p, c = measure(net, Options(tiles=t))
            one = c["cycles"] if t == 1 else one
            rows.append(dict(network=net, tiles=t, cycles=c["cycles"], estimate=round(p.est_cycles), speedup=round(one / c["cycles"], 2),
                             tile_busy=round(sum(c["busy"][:t]) / t / c["cycles"], 2), loader_busy=round(c["busy"][-1] / c["cycles"], 2),
                             macs_per_cycle=round(g.macs() / c["cycles"], 1), instructions=len(p.code), weight_words=c["wm"]))
    write("scaling.csv", rows)
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for net, col in (("resnet", BLUE), ("mlp", ORANGE)):
        r = [q for q in rows if q["network"] == net]
        ax.plot([q["tiles"] for q in r], [q["speedup"] for q in r], "o-", color=col)
        ax.annotate({"resnet": "residual CNN", "mlp": "fully connected"}[net], (8, r[-1]["speedup"]), xytext=(-4, 8), textcoords="offset points", ha="right", color=INK)
    ax.plot([1, 8], [1, 8], "--", color="#bbbbbb", lw=1); ax.annotate("ideal", (5.6, 5.9), color=MUTED, ha="right")
    ax.set(xlabel="tiles", ylabel="speed-up over one tile", xticks=[1, 2, 4, 8], ylim=(0, 8.5), title="Scaling, measured on the RTL")
    fig.tight_layout(); fig.savefig(OUT / "scaling.png"); plt.close(fig)

    full, rows = dict(contexts=2, dynamic=True, tune=True, overlap=True), []
    for name, off in (("all optimisations", {}), ("one weight context", dict(contexts=1)), ("layers one after another", dict(overlap=False)),
                      ("static block-to-tile mapping", dict(dynamic=False)), ("no strip-size search", dict(tune=False)),
                      ("none", dict(contexts=1, dynamic=False, tune=False, overlap=False))):
        r = dict(configuration=name)
        for net in ("resnet", "mlp"):
            r[net] = measure(net, Options(**(full | off)))[2]["cycles"]
        rows.append(r)
    for r in rows:
        for net in ("resnet", "mlp"): r[net + "_slowdown"] = round(r[net] / rows[0][net], 2)
    write("ablation.csv", rows)
    timeline()


def timeline():
    with tempfile.TemporaryDirectory() as d:
        g, p, c = measure("resnet", Options(), workdir=d, plusargs=["+trace"])
        tr = [tuple(map(int, l.split())) for l in open(pathlib.Path(d) / "trace.txt")]
    units = [0, 1, 2, 3, 8, 9]
    prog = {u: [i for i in p.code if i.unit == u and i.op != "END"] for u in units}
    owner = {id(p.code[k]): n for n, l in enumerate(p.layers) for k in range(l["first"], l["last"] + 1)}
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(9, 2.9))
    seen = {}
    for u, k, a, b in tr:
        n = owner[id(prog[units[u]][k])]
        ax.broken_barh([(a, b - a)], (5 - u - .4, .8), color=cmap(n), lw=0)
        if u < 5: seen.setdefault(n, []).append((a + b) / 2)
    for n, m in seen.items():
        if p.layers[n]["name"] not in ("gap", "fc", "r2"): ax.text(np.median(m), 5.62, p.layers[n]["name"], ha="center", color=INK, fontsize=8.5)
    ax.set(yticks=range(6), yticklabels=["loader", "vector", "tile 3", "tile 2", "tile 1", "tile 0"], xlabel="clock cycle", xlim=(0, c["cycles"]), ylim=(-.6, 6.1))
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "timeline.png"); plt.close(fig)


def energy():
    e = {r["name"]: float(r["pj"]) for r in csv.DictReader(open(ROOT / "data/energy.csv"))}
    rows = []
    for net in ("resnet", "mlp"):
        g, _, c = measure(net, Options())
        conv = c["evals"] * 64
        r = dict(network=net, adc=conv * 5 * e["adc_bit"], shift_add=conv * e["shift_add"], array=c["rows"] * e["row"] + conv * e["column"],
                 global_buffer=c["gb"] * e["gb_word"], psum_buffer=c["pb"] * 16 * e["pb_lane"], weight_dram=c["wm"] * e["dram_word"])
        r = {k: v if k == "network" else round(v / 1e6, 3) for k, v in r.items()}
        r["on_chip_uJ"] = round(sum(v for k, v in r.items() if k not in ("network", "weight_dram")), 3)
        r["digital_mac_only_uJ"] = round(g.macs() * e["mac_digital"] / 1e6, 3)
        rows.append(r)
    write("energy.csv", rows)
    parts = [("ADC", "adc"), ("array", "array"), ("shift-add", "shift_add"), ("global buffer", "global_buffer"), ("partial sums", "psum_buffer"), ("weight DRAM", "weight_dram")]
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.7), sharey=True)
    for ax, r, t in zip(axs, rows, ("residual CNN", "fully connected")):
        v = [r[k] for _, k in parts]
        ax.barh([n for n, _ in parts], v, color=[BLUE] * 5 + [ORANGE], height=.65); ax.invert_yaxis() if ax is axs[0] else None
        for i, x in enumerate(v): ax.text(x + max(v) * .02, i, f"{x:.2f}", va="center", color=INK)
        ax.set(title=t, xlabel="µJ per image", xlim=(0, max(v) * 1.18)); ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "energy.png"); plt.close(fig)


def _acc(job):
    sigma, bits, n, seed = job
    g, _ = load(ROOT / "data/resnet.npz")
    x, y = images("resnet")
    a, ok = Analog(sigma, bits, seed), 0
    for i in range(0, n, 50):
        ok += (reference.run(g, x[i:min(i + 50, n)], a)[g.output][:, 0, 0].argmax(1) == y[i:min(i + 50, n)]).sum()
    return ok / n, a.hist


def analog(n=400):
    jobs = [(s, 5, n, 1) for s in (0, .1, .125, .15, .175, .2, .25, .3)] + [(0, b, n, 1) for b in (4, 3, 2)]
    with mp.Pool(4) as pool: res = pool.map(_acc, jobs, chunksize=1)
    write("analog.csv", [dict(sigma_lsb=j[0], adc_bits=j[1], images=n, accuracy=round(float(r[0]), 4)) for j, r in zip(jobs, res)])
    h = res[0][1] / res[0][1].sum()
    write("count_histogram.csv", [dict(count=i, fraction=f"{v:.6f}") for i, v in enumerate(h)])
    fig, (a, b) = plt.subplots(1, 2, figsize=(8, 2.9))
    a.plot([j[0] for j in jobs[:8]], [100 * r[0] for r in res[:8]], "o-", color=BLUE)
    a.set(xlabel="error per conversion, sigma in counts", ylabel="accuracy, %", ylim=(0, 100), title="Conversion noise")
    b.bar(range(17), 100 * h, color=BLUE, width=.75)
    b.set(xlabel="conducting cells per column and group", ylabel="share of conversions, %", title=f"Only {100 * h[8:].sum():.3f} % of counts exceed 3 bits", xticks=range(0, 17, 2))
    b.grid(axis="x", visible=False); fig.tight_layout(); fig.savefig(OUT / "analog.png"); plt.close(fig)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["performance", "energy", "analog"]:
        globals()[name]()
