#!/usr/bin/env python3
"""
eval_snr.py -- float accuracy vs SNR for one or more trained runs, on held-out frames.

    python3 model/eval_snr.py --runs networks/C4-24 networks/C3-24-K15 networks/C3-24-K31 --out snr_float
    python3 model/eval_snr.py --runs runs/C4-24 --full     # a train.py run: its whole 20% test split

By default it uses eval.hdf5 (stratified: the same frames per class at every SNR, all from
the held-out test split), so every run is scored on identical frames and the curves are
directly comparable. --full uses the run's own test split from split.npz -- more frames,
but slower, and only comparable between runs sharing that split.

This is the float reference. The integer direct and FFT versions of each network come
from quant_eval.py, scored on the same frames.
"""
import argparse, json, os
import numpy as np, h5py

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True, help="folders with arch.json and models/, e.g. networks/C4-24 or a train.py run")
ap.add_argument("--eval", default=os.path.join(os.environ.get("RADIOML_DATA", "."), "eval.hdf5"))
ap.add_argument("--full", action="store_true", help="use the run's own test split instead")
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--out", default="snr_float")
a = ap.parse_args()

from tensorflow import keras
FULL = os.path.join(os.environ.get("RADIOML_DATA", "."), "GOLD_XYZ_OSC.0001_1024.hdf5")

def frames(run):
    if not a.full:
        with h5py.File(a.eval, "r") as f:
            return f["X"][:].astype(np.float32), np.argmax(f["Y"][:], 1), f["Z"][:, 0]
    idx = np.sort(np.load(os.path.join(run, "split.npz"))["test"])
    with h5py.File(FULL, "r") as f:
        X = np.concatenate([f["X"][idx[i:i+4096]] for i in range(0, len(idx), 4096)]).astype(np.float32)
        return X, np.argmax(f["Y"][idx], 1), f["Z"][idx, 0]

results = {}
for run in a.runs:
    tag = os.path.basename(run.rstrip("/"))
    model = keras.models.load_model(os.path.join(run, "models", "best_model.keras"))
    X, y, z = frames(run)
    pred = np.argmax(model.predict(X, batch_size=a.batch, verbose=0), 1)
    snrs = np.unique(z)
    acc = [float(np.mean(pred[z == s] == y[z == s])) for s in snrs]
    arch = json.load(open(os.path.join(run, "arch.json"))) if os.path.exists(os.path.join(run, "arch.json")) else {}
    results[tag] = dict(snr=snrs.tolist(), acc=acc, overall=float(np.mean(pred == y)),
                        high=float(np.mean(pred[z >= 0] == y[z >= 0])), params=model.count_params(),
                        arch=arch)
    print(f"{tag:<10s} params {model.count_params():>7,d}   overall {100*results[tag]['overall']:5.2f}%   "
          f"SNR>=0 dB {100*results[tag]['high']:5.2f}%   ({len(y):,} frames)")

json.dump(results, open(a.out + ".json", "w"), indent=2)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7, 4))
for tag, r in results.items():
    ax.plot(r["snr"], r["acc"], marker="o", ms=3, label=f"{tag} ({r['params']:,} params)")
ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1)
ax.grid(alpha=0.3); ax.legend(frameon=False); fig.tight_layout()
fig.savefig(a.out + ".png", dpi=200); fig.savefig(a.out + ".pdf")
print(f"wrote {a.out}.png / .pdf / .json")