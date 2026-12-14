#!/usr/bin/env python3
"""
Draw the calibration and evaluation subsets of RadioML from the held-out test split.

    python3 model/make_eval_subsets.py --n-eval 20 --n-calib 1 --out-dir $RADIOML_DATA

Writes calib.hdf5 (624 frames) and eval.hdf5 (12,480 frames), each with X, Y, Z and the index
of every frame in GOLD_XYZ_OSC.0001_1024.hdf5. Both come from the 20% test split of train.py
(train_test_split with random_state=42), so no network was trained on them. Every class and
SNR gets n-calib and n-eval frames, with no frame in both. The default seed, 2026, gives the
subsets of the dissertation.
"""
import argparse, os
import numpy as np
import h5py

ap = argparse.ArgumentParser()
ap.add_argument("--full", default=os.path.join(os.environ.get("RADIOML_DATA", "."),
                                               "GOLD_XYZ_OSC.0001_1024.hdf5"))
ap.add_argument("--out-dir", default=os.environ.get("RADIOML_DATA", "."))
ap.add_argument("--n-eval", type=int, default=20, help="frames per (class, SNR) cell")
ap.add_argument("--n-calib", type=int, default=1, help="frames per (class, SNR) cell")
ap.add_argument("--snr-step", type=int, default=2,
                help="keep every SNR divisible by this (2 = all 26 values, 4 = 13)")
ap.add_argument("--no-held-out", action="store_true",
                help="draw from all frames, including those train.py trains on")
ap.add_argument("--seed", type=int, default=2026)
a = ap.parse_args()

with h5py.File(a.full, "r") as f:
    N = f["Z"].shape[0]
    Z = f["Z"][:, 0].astype(np.int64)
    cls = np.empty(N, dtype=np.int64)
    for s in range(0, N, 262144):                      # Y is large; argmax in blocks
        cls[s:s + 262144] = np.argmax(f["Y"][s:s + 262144], axis=1)
print(f"{a.full}: {N:,} frames, classes {cls.max()+1}, SNR {Z.min()}..{Z.max()} dB")

if a.no_held_out:
    pool = np.arange(N)
    print("  drawing from ALL frames (--no-held-out): results may include training data")
else:
    from sklearn.model_selection import train_test_split
    _, pool = train_test_split(np.arange(N), test_size=0.2, random_state=42)
    print(f"  drawing from the held-out test split: {len(pool):,} frames")

snrs = [s for s in np.unique(Z) if s % a.snr_step == 0]
rng = np.random.default_rng(a.seed)
calib, evl = [], []
pool_mask = np.zeros(N, dtype=bool); pool_mask[pool] = True
for c in range(cls.max() + 1):
    for s in snrs:
        idx = np.where(pool_mask & (cls == c) & (Z == s))[0]
        need = a.n_calib + a.n_eval
        if len(idx) < need:
            raise SystemExit(f"cell class {c} SNR {s}: {len(idx)} frames, need {need}")
        pick = rng.choice(idx, need, replace=False)
        calib.append(pick[:a.n_calib]); evl.append(pick[a.n_calib:])
calib = np.sort(np.concatenate(calib)); evl = np.sort(np.concatenate(evl))
assert not np.intersect1d(calib, evl).size

def write(path, idx):
    with h5py.File(a.full, "r") as fi, h5py.File(path, "w") as fo:
        X = fo.create_dataset("X", (len(idx), 1024, 2), dtype="float32")
        Y = fo.create_dataset("Y", (len(idx), fi["Y"].shape[1]), dtype=fi["Y"].dtype)
        fo.create_dataset("Z", data=Z[idx].reshape(-1, 1))
        fo.create_dataset("index", data=idx)            # position in the full file
        for s in range(0, len(idx), 2048):              # h5py wants sorted index lists
            blk = idx[s:s + 2048]
            X[s:s + len(blk)] = fi["X"][blk]
            Y[s:s + len(blk)] = fi["Y"][blk]
    print(f"  wrote {path}: {len(idx):,} frames")

os.makedirs(a.out_dir, exist_ok=True)
write(os.path.join(a.out_dir, "calib.hdf5"), calib)
write(os.path.join(a.out_dir, "eval.hdf5"), evl)
print(f"\n{len(snrs)} SNR values x {cls.max()+1} classes: "
      f"{a.n_calib}/cell calibration, {a.n_eval}/cell evaluation")