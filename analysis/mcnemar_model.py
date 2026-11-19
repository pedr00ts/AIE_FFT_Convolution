#!/usr/bin/env python3
"""mcnemar_model.py -- paired exact McNemar of a board run against its int16 model (same frames).

    python3 analysis/mcnemar_model.py --frames results/frames/frames_12480.csv \
        --preds results/model/quant_C3-24-K15_preds.npz --impl fft results/board/out_full_f24_fft_rnd.txt

For each board output file: accuracy of board and model, frames only the model gets right (b),
only the board gets right (c), exact two-sided McNemar p (binomial test of b vs c), for all
frames and for SNR >= 0 dB. Same p as mcnemar_hw.py and quant_eval.mcnemar_p.
"""
import argparse, csv, math
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--frames", required=True)
ap.add_argument("--preds", required=True)
ap.add_argument("--impl", choices=("direct", "fft"), required=True)
ap.add_argument("outs", nargs="+")
a = ap.parse_args()

rows = list(csv.DictReader(open(a.frames)))
ev = np.array([int(r["eval_index"]) for r in rows])
true = np.array([int(r["true"]) for r in rows]); snr = np.array([int(r["snr"]) for r in rows])
model = np.load(a.preds)[a.impl][ev]


def argmax(p):
    v = [int(t) for ln in open(p) if not ln.startswith(("T ", "TLAST")) for t in ln.split()]
    return np.array(v[: len(rows) * 24]).reshape(-1, 24).argmax(1)


def p_exact(b, c):
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


for o in a.outs:
    got = argmax(o)
    print(o)
    for lab, m in (("all frames ", np.ones(len(rows), bool)), ("SNR >= 0 dB", snr >= 0)):
        mr, br = model[m] == true[m], got[m] == true[m]
        b, c = int((mr & ~br).sum()), int((br & ~mr).sum())
        print(f"  {lab}  n {m.sum():5d}   model {100*mr.mean():.2f}%   board {100*br.mean():.2f}%   "
              f"board-model {100*(br.mean()-mr.mean()):+.2f} pts   only model right {b}, only board right {c}   "
              f"McNemar p = {p_exact(b, c):.3g}")