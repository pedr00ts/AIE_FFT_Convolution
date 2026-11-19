#!/usr/bin/env python3
"""snr_table.py -- per-SNR accuracy of several board runs, one CSV.

    python3 analysis/snr_table.py --frames results/frames/frames_12480.csv --out board_snr.csv \
        C4-24_direct=results/board/out_full_d24_xe.txt  C4-24_fft=results/board/out_full_d24_fft_rnd.txt \
        C3-24-K15_direct=results/board/out_full_f24_xe.txt  C3-24-K15_fft=results/board/out_full_f24_fft_rnd.txt

One row per SNR (and a final "all" row): number of frames, then each design's accuracy in %.
"""
import argparse, csv
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--frames", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("runs", nargs="+", help="name=out_file")
a = ap.parse_args()

rows = list(csv.DictReader(open(a.frames)))
true = np.array([int(r["true"]) for r in rows]); snr = np.array([int(r["snr"]) for r in rows])
acc = {}
for spec in a.runs:
    name, path = spec.split("=", 1)
    v = [int(t) for ln in open(path) if not ln.startswith(("T ", "TLAST")) for t in ln.split()]
    acc[name] = np.array(v[: len(rows) * 24]).reshape(-1, 24).argmax(1) == true

with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["snr_db", "frames"] + list(acc))
    for s in np.unique(snr):
        m = snr == s
        w.writerow([int(s), int(m.sum())] + [f"{100*acc[k][m].mean():.2f}" for k in acc])
    w.writerow(["all", len(rows)] + [f"{100*acc[k].mean():.2f}" for k in acc])
print(f"wrote {a.out}: {len(np.unique(snr))} SNR rows x {len(acc)} designs")