#!/usr/bin/env python3
"""
Interval and latency of a timing simulation, from its output file.

    python3 analysis/sim_interval.py designs/C3-8/direct/aiesimulator_output/data/data_o.txt

The values are cut into inferences of 24, and each inference takes the time of the T line
before its first value.
  latency     time of the first output from the start of the simulation
  interval    mean time between outputs over the second half of the run
  throughput  1 / interval
"""
import re, sys
import numpy as np

NCLASS = 24
SCALE = {"ps": 1e-6, "ns": 1e-3, "us": 1.0, "ms": 1e3}

def stamps(path):
    t, n, starts = None, 0, []
    for ln in open(path):
        m = re.match(r"^T\s+([\d.]+)\s*(\w+)", ln)
        if m:
            t = float(m.group(1)) * SCALE[m.group(2)]; continue
        if ln.startswith("TLAST"):
            continue
        for _ in ln.split():
            if n % NCLASS == 0:
                starts.append(t)
            n += 1
    return np.array(starts, dtype=float), n

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "aiesimulator_output/data/data_o.txt"
    s, n = stamps(path)
    if n == 0 or s.size == 0 or s[0] is None:
        sys.exit(f"{path}: no output (the simulation deadlocked or did not run)")
    full = n // NCLASS
    print(f"{path}: {full} inferences ({n} values)" + ("" if n % NCLASS == 0 else f", {n % NCLASS} values left over"))
    print(f"  latency (first output)   {s[0]:10.2f} us")
    if s.size > 1:
        d = np.diff(s); tail = d[len(d) // 2:]
        iv = float(tail.mean())
        print(f"  interval, steady state   {iv:10.2f} us   ({1e6 / iv:9.1f} inferences/s)")
        print(f"  interval, first / median {d[0]:10.2f} / {float(np.median(d)):.2f} us")
        span = (s[-1] - s[0]) / (s.size - 1)
        print(f"  first-to-last span / (n-1) {span:8.2f} us   ({1e6 / span:9.1f} inferences/s, the DSE measure)")
