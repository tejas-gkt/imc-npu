"""Run compiled programs on the RTL with Verilator."""
import atexit
import fcntl
import functools
import hashlib
import os
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np

from .hostio import pack, unpack

ROOT = pathlib.Path(__file__).resolve().parents[1]
COUNTERS = ["cycles", "evals", "rows", "gb", "pb", "wm"]


@functools.lru_cache(None)
def simulator(nt, lat=8):
    """Build once per source version; parallel test workers share the result."""
    src = [*sorted((ROOT / "rtl").glob("*.sv*")), ROOT / "tb/tb_npu.sv"]
    tag = hashlib.sha1(b"".join(p.read_bytes() for p in src)).hexdigest()[:12]
    d = ROOT / f"build/nt{nt}_lat{lat}_{tag}"
    d.parent.mkdir(exist_ok=True)
    with open(d.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (d / "ok").exists():
            shutil.rmtree(d, ignore_errors=True)
            r = subprocess.run(["verilator", "--binary", "--timing", "--trace", "--timescale", "1ns/1ps", "-O3", "-CFLAGS", "-O2", "-j", "2",
                                "-Wno-fatal", "-Wno-lint", "-Wno-style", f"-I{ROOT / 'rtl'}", f"-GNT={nt}", f"-GLAT={lat}",
                                "--top", "tb_npu", "--Mdir", str(d), *[str(p) for p in src if p.suffix == ".sv"]],
                               capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError("\n".join(l for l in r.stderr.splitlines() if "%Error" in l))
            (d / "ok").touch()
    return d / "Vtb_npu"


def run(prog, xs, tiles, stall=0, lat=8, workdir=None, plusargs=()):
    """Returns (outputs, [counters]) for a batch of input maps."""
    with tempfile.TemporaryDirectory() as tmp:
        d = pathlib.Path(workdir or tmp)
        d.mkdir(parents=True, exist_ok=True)
        (d / "prog.hex").write_text("\n".join(f"{v:064x}" for v in prog.binary()) + "\n")
        (d / "wm.hex").write_text("\n".join(f"{v:016x}" for v in prog.weights) + "\n")
        (d / "in.hex").write_text("\n".join(f"{int(w):016x}" for x in xs for w in pack(prog.input, x)) + "\n")
        i, o = prog.input, prog.output
        r = subprocess.run([str(simulator(tiles, lat)), f"+dir={d}", f"+n={len(xs)}", f"+np={len(prog.code)}", f"+stall={stall}",
                            f"+ib={i.base}", f"+is={i.size}", f"+ob={o.base}", f"+os={o.size}", *plusargs],
                           capture_output=True, text=True)
        if r.returncode or "TIMEOUT" in r.stdout:
            raise RuntimeError(r.stdout[-2000:] + r.stderr[-2000:])
        out, cnt = [], []
        for line in (d / "out.txt").read_text().splitlines():
            v = line.split()
            out.append(unpack(o, [int(w, 16) for w in v[:o.size]]))
            c = list(map(int, v[o.size:]))
            cnt.append(dict(zip(COUNTERS, c)) | {"busy": c[len(COUNTERS):]})
        return np.array(out), cnt
