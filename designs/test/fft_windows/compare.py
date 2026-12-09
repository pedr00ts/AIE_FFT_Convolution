#!/usr/bin/env python3
"""x86 against aiesim for every FFT configuration, block by block within each firing."""
import os
import numpy as np
from configs import CONFIGS, ITER, unpack

def load(p):
    if not os.path.exists(p): return None
    return np.array([int(v) for l in open(p) if not l.startswith("T") for v in l.split()], dtype=np.int64)

print(f"{'config':9s} {'x86=aie':>14s}   differing values per block of a firing")
for name, n, fr, inv, sh, casc in map(unpack, CONFIGS):
    x = load(f"x86simulator_output/data/out_{name}.txt"); a = load(f"aiesimulator_output/data/out_{name}.txt")
    if x is None or a is None or len(x) != len(a) or len(x) != ITER * fr * n * 2:
        print(f"{name:9s} {'missing/short':>14s}   x86 {None if x is None else len(x)}, aie {None if a is None else len(a)}"); continue
    d = (x != a).reshape(ITER, fr, n * 2).sum(axis=(0, 2))
    tot = int(d.sum())
    print(f"{name:9s} {('same' if tot == 0 else f'{tot}/{len(x)} diff'):>14s}   {d.tolist()}")
