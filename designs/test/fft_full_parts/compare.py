#!/usr/bin/env python3
"""Compare every output of the unit test: x86 against aiesim, and each against the exact
expected values where there are some."""
import os
import numpy as np

def load(p):
    if not os.path.exists(p): return None
    return np.array([int(v) for l in open(p) if not l.startswith("T") for v in l.split()], dtype=np.int64)

GOLD = {"ya": "gold_chain", "yb": "gold_chain", "ys": "gold_chain", "yt": "gold_chain",
        "yf": "gold_front", "yv": "gold_save", "y2a": "gold_chain_h0", "y2b": "gold_chain_h1"}
WHAT = {"ya": "cascade chain, 8-lane transfers (as built)", "yb": "cascade chain, 4-lane transfers",
        "ys": "cascade chain, 8-lane, saturation set", "yt": "cascade chain, 4-lane, saturation set",
        "yc": "inverse FFT, 4 x 1024 per firing", "yf": "frontend, one channel, one block",
        "yv": "save kernel, 4 channels, one block",
        "y2a": "chain ending in two outputs: first half", "y2b": "chain ending in two outputs: second half"}
print(f"{'out':4s} {'what':42s} {'x86=aie':>10s} {'x86=exp':>10s} {'aie=exp':>10s}")
for k, w in WHAT.items():
    x = load(f"x86simulator_output/data/{k}.txt"); a = load(f"aiesimulator_output/data/{k}.txt")
    g = load(f"data/{GOLD[k]}.txt") if k in GOLD else None
    def cmp(u, v):
        if u is None or v is None: return "-"
        n = min(len(u), len(v))
        if n == 0: return "empty"
        bad = int(np.sum(u[:n] != v[:n]))
        return "same" if bad == 0 and len(u) == len(v) else f"{bad}/{n} diff" + ("" if len(u) == len(v) else f" len {len(u)}/{len(v)}")
    print(f"{k:4s} {w:42s} {cmp(x, a):>10s} {cmp(x, g):>10s} {cmp(a, g):>10s}")
