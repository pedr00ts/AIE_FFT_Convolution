#!/usr/bin/env python3
"""Compare every output of the fft_full_lat unit test: x86 against aiesim, and each against the
exact expected values where there are some."""
import os
import numpy as np

def load(p):
    if not os.path.exists(p): return None
    return np.array([int(v) for l in open(p) if not l.startswith("T") for v in l.split()], dtype=np.int64)

WHAT = {"y4a": "chain ending in last4: output 0", "y4b": "chain ending in last4: output 1",
        "y4c": "chain ending in last4: output 2", "y4d": "chain ending in last4: output 3",
        "yv0": "vector w1 frontend, K 7, channel I", "yv1": "vector w1 frontend, K 7, channel Q",
        "yv31": "vector w1 frontend, K 31, channel Q", "ys1": "scalar w1 frontend, K 7, channel Q",
        "yi": "inverse FFT, 4 x 256 per firing"}
print(f"{'out':5s} {'what':38s} {'x86=aie':>10s} {'x86=exp':>10s} {'aie=exp':>10s}")
for k, w in WHAT.items():
    x = load(f"x86simulator_output/data/{k}.txt"); a = load(f"aiesimulator_output/data/{k}.txt")
    g = load(f"data/gold_{k}.txt")
    def cmp(u, v):
        if u is None or v is None: return "-"
        n = min(len(u), len(v))
        if n == 0: return "empty"
        bad = int(np.sum(u[:n] != v[:n]))
        return "same" if bad == 0 and len(u) == len(v) else f"{bad}/{n} diff" + ("" if len(u) == len(v) else f" len {len(u)}/{len(v)}")
    print(f"{k:5s} {w:38s} {cmp(x, a):>10s} {cmp(x, g):>10s} {cmp(a, g):>10s}")
