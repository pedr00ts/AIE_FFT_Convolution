#!/usr/bin/env python3
"""
board_eval.py -- the fixed frame set for on-board accuracy, and its scoring.

  1. Make the input file once (the same frames for every design):

     python3 analysis/board_eval.py make --eval $RADIOML_DATA/eval.hdf5 \
         --calib designs/C4-24/direct/data/calib.json --per-cell 2 --out board_set

     Writes board_set/data_iq_board.txt (int16, data_iq.txt format, N frames back to back)
     and board_set/frames.csv (row, eval index, true class, SNR). 2 frames per
     (class, SNR) cell = 24 x 26 x 2 = 1,248 frames, stratified like eval.hdf5 itself.
     Frames are the first --per-cell of each cell's 20, so the choice is deterministic.
     --per-cell 20 gives all 12,480 evaluation frames. results/frames/ holds the frames.csv
     of both sets.

     The input scale comes from the design's data/calib.json (frozen at calibration), never
     from these frames. All designs share one calibration subset, so their sc_iq should
     be identical; the script prints it, and 'make' refuses if --check-calib files disagree.

  2. After the board run, score one design's output:

     python3 analysis/board_eval.py score --frames results/frames/frames_12480.csv \
         --got results/board/out_full_d24_xe.txt --preds results/model/quant_C4-24_preds.npz \
         --impl direct

     --got: the host's output, 24 int16 values per inference (any whitespace layout).
     --preds: quant_eval.py's _preds.npz for that network (int16 model predictions on all
     12,480 eval frames, in eval.hdf5 order). Reports agreement with the int16 model
     (overall and SNR >= 0 dB), accuracy against the labels, and lists the mismatches.
"""
import argparse, csv, json, sys
import numpy as np

NCLASS = 24


def cmd_make(a):
    import h5py
    sc = json.load(open(a.calib))["sc_iq"]
    for other in a.check_calib:
        s2 = json.load(open(other))["sc_iq"]
        if abs(s2 - sc) > 1e-12 * abs(sc):
            sys.exit(f"sc_iq differs: {a.calib} {sc:.9e} vs {other} {s2:.9e} -- one input file per design needed")
    with h5py.File(a.eval, "r") as f:
        X = f["X"][:].astype(np.float32)
        true = np.argmax(f["Y"][:], axis=1)
        snr = f["Z"][:, 0].astype(int)
    pick = []
    for c in range(true.max() + 1):
        for s in np.unique(snr):
            idx = np.where((true == c) & (snr == s))[0]
            if len(idx) < a.per_cell:
                sys.exit(f"cell class {c} SNR {s}: only {len(idx)} frames")
            pick.extend(idx[: a.per_cell])
    pick = np.array(pick)
    q = np.clip(np.round(X[pick] / sc), -32768, 32767).astype(np.int16)   # same rule as gen_vectors
    clip = np.mean(np.abs(X[pick]) > 32767 * sc)
    import os
    os.makedirs(a.out, exist_ok=True)
    np.savetxt(os.path.join(a.out, "data_iq_board.txt"), q.reshape(-1, 4), fmt="%d %d %d %d")
    with open(os.path.join(a.out, "frames.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["row", "eval_index", "true", "snr"])
        for r, i in enumerate(pick):
            w.writerow([r, int(i), int(true[i]), int(snr[i])])
    print(f"sc_iq = {sc:.9e} from {a.calib}; {100*clip:.3f}% of samples saturate")
    print(f"wrote {len(pick)} frames ({a.per_cell} per cell) to {a.out}/data_iq_board.txt "
          f"({q.size} int16 values) and frames.csv")
    print(f"host: NUM_ITER = {len(pick)}, input {q.size*2} bytes, output {len(pick)*NCLASS*2} bytes")


def load_out(path, n):
    vals = []
    for ln in open(path):
        if ln.startswith("T ") or ln.startswith("TLAST"):
            continue
        vals.extend(int(t) for t in ln.split())
    a = np.array(vals, dtype=np.int64)
    if a.size < n * NCLASS:
        sys.exit(f"{path}: {a.size} values, need {n*NCLASS} for {n} frames")
    if a.size > n * NCLASS:
        print(f"note: {path} has {a.size} values; using the first {n*NCLASS}")
    return a[: n * NCLASS].reshape(n, NCLASS)


def cmd_score(a):
    rows = list(csv.DictReader(open(a.frames)))
    ev = np.array([int(r["eval_index"]) for r in rows])
    true = np.array([int(r["true"]) for r in rows])
    snr = np.array([int(r["snr"]) for r in rows])
    got = load_out(a.got, len(rows)).argmax(axis=1)
    P = np.load(a.preds)
    model = P[a.impl][ev]
    if "true" in P and not np.array_equal(P["true"][ev], true):
        sys.exit("labels in --preds and frames.csv disagree: wrong eval.hdf5 or wrong npz")
    hi = snr >= 0
    agree = got == model
    print(f"{a.got}  ({a.impl}, {len(rows)} frames)")
    print(f"  agreement with int16 model : {agree.sum()}/{len(rows)} = {100*agree.mean():.2f}%   "
          f"SNR >= 0 dB: {agree[hi].sum()}/{hi.sum()} = {100*agree[hi].mean():.2f}%")
    print(f"  accuracy vs labels (board) : {100*np.mean(got == true):.2f}%   SNR >= 0 dB: {100*np.mean(got[hi] == true[hi]):.2f}%")
    print(f"  accuracy vs labels (model) : {100*np.mean(model == true):.2f}%   SNR >= 0 dB: {100*np.mean(model[hi] == true[hi]):.2f}%")
    bad = np.where(~agree)[0]
    if len(bad):
        print(f"  mismatches ({len(bad)}): row, eval index, SNR, board, model, true")
        for r in bad[:40]:
            print(f"    {r:5d} {ev[r]:6d} {snr[r]:4d} dB  {got[r]:2d} {model[r]:2d} {true[r]:2d}")
        if (snr[bad] >= 0).any():
            print("  WARNING: mismatches at SNR >= 0 dB -- not the expected near-tie behaviour; check RTPs/layout")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
m = sub.add_parser("make")
m.add_argument("--eval", required=True)
m.add_argument("--calib", required=True, help="a design's data/calib.json (frozen input scale)")
m.add_argument("--check-calib", nargs="*", default=[], help="other designs' calib.json, must match")
m.add_argument("--per-cell", type=int, default=2)
m.add_argument("--out", default="board_set")
s = sub.add_parser("score")
s.add_argument("--frames", required=True)
s.add_argument("--got", required=True)
s.add_argument("--preds", required=True)
s.add_argument("--impl", choices=("direct", "fft"), required=True)
a = ap.parse_args()
cmd_make(a) if a.cmd == "make" else cmd_score(a)