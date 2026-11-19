#!/usr/bin/env python3
"""mcnemar_hw.py -- paired comparison of two board runs on the same frames (direct vs FFT).

    python3 analysis/mcnemar_hw.py results/frames/frames_12480.csv \
        results/board/out_full_d24_xe.txt results/board/out_full_d24_fft_rnd.txt

For all frames and for SNR >= 0 dB: accuracy of each run, the frames only A gets right (b)
and only B gets right (c), and the exact two-sided McNemar p-value (binomial test of b vs c).
"""
import csv, math, sys
import numpy as np

fr, pa, pb = sys.argv[1:4]
rows = list(csv.DictReader(open(fr)))
true = np.array([int(r["true"]) for r in rows]); snr = np.array([int(r["snr"]) for r in rows])


def argmax(p):
    v = [int(t) for ln in open(p) if not ln.startswith(("T ", "TLAST")) for t in ln.split()]
    return np.array(v[: len(rows) * 24]).reshape(-1, 24).argmax(1)


def p_exact(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    lp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    m = max(lp)
    return min(1.0, 2 * math.exp(m) * sum(math.exp(x - m) for x in lp))


A, B = argmax(pa) == true, argmax(pb) == true
print(f"A = {pa}\nB = {pb}")
for name, m in (("all frames", np.ones(len(rows), bool)), ("SNR >= 0 dB", snr >= 0)):
    a, bb = A[m], B[m]
    b, c = int((a & ~bb).sum()), int((~a & bb).sum())
    print(f"{name:12s} n {m.sum():5d}   A {100*a.mean():6.2f}%   B {100*bb.mean():6.2f}%   "
          f"B-A {100*(bb.mean()-a.mean()):+.2f} pts   only A right {b}, only B right {c}   McNemar p = {p_exact(b, c):.3g}")