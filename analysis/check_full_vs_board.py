#!/usr/bin/env python3
"""
The full-set run must reproduce the 1,248-frame run exactly.

    python3 analysis/check_full_vs_board.py results/board/out_d24_xe.txt results/board/out_full_d24_xe.txt

The 1,248 frames are the first two of each cell, so they are also in the full set, and their
outputs must be identical in both runs.
"""
import csv, sys
import numpy as np


def load(p):
    v = [int(t) for ln in open(p) if not ln.startswith(("T ", "TLAST")) for t in ln.split()]
    return np.array(v).reshape(-1, 24)


small, full = load(sys.argv[1]), load(sys.argv[2])
fs = {int(r["eval_index"]): int(r["row"]) for r in csv.DictReader(open("board_set/frames.csv"))}
ff = {int(r["eval_index"]): int(r["row"]) for r in csv.DictReader(open("board_set_full/frames.csv"))}
print(f"{sys.argv[1]}: {len(small)} rows   {sys.argv[2]}: {len(full)} rows (expect 1248 and 12480)")
same = [e for e, r in fs.items() if np.array_equal(small[r], full[ff[e]])]
print(f"identical rows: {len(same)}/{len(fs)}")
for e in [e for e in fs if e not in set(same)][:5]:
    print(f"  eval {e}: board {small[fs[e]][:6]}...  full {full[ff[e]][:6]}...")