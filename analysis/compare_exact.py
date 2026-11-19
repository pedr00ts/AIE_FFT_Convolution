#!/usr/bin/env python3
"""compare_exact.py -- exact equality of two network outputs (sync build vs async build).

    python3 compare_exact.py SYNC_data_o.txt ASYNC_data_o.txt [--per 24]

Reads every value in both files (T and TLAST lines skipped), splits them into inferences of
--per values (24 class outputs for the RadioML networks) and reports how many inferences
differ. The async kernels change only buffer handling, so the gate is: same length and
0 differing inferences. With aiesimulator outputs it also prints the first-output time and
the mean interval of each file.
"""
import argparse, re
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--per", type=int, default=24)
a = ap.parse_args()


def read(path):
    vals, times, cur = [], [], None
    for ln in open(path):
        ln = ln.strip()
        if not ln or ln == "TLAST":
            continue
        if ln.startswith("T "):
            m = re.match(r"T\s+(\d+)\s*(ps|ns|us)", ln)
            cur = int(m.group(1)) * {"ps": 1e-6, "ns": 1e-3, "us": 1.0}[m.group(2)]
            continue
        for t in ln.split():
            vals.append(int(t)); times.append(cur)
    return np.array(vals, np.int64), times


res = {}
for p in (a.a, a.b):
    v, t = read(p)
    n = len(v) // a.per
    line = f"{p}: {len(v)} values = {n} inferences"
    if t and t[0] is not None and n:
        first = [t[i * a.per] for i in range(n)]
        line += f", first output {first[0]:.1f} us"
        if n > 2:
            line += f", mean interval {np.mean(np.diff(first[1:])):.2f} us (inference 2 on)"
    print(line)
    res[p] = v
x, y = res[a.a], res[a.b]
n = min(len(x), len(y)) // a.per
bad = [i for i in range(n) if not np.array_equal(x[i * a.per:(i + 1) * a.per], y[i * a.per:(i + 1) * a.per])]
if len(x) != len(y):
    print(f"LENGTHS DIFFER ({len(x)} vs {len(y)})")
print(f"{n - len(bad)}/{n} inferences identical" + (f"; first differing: {bad[:10]}" if bad else ""))
