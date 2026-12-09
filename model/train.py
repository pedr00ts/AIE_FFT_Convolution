"""
train.py -- trains a convolutional modulation classifier on RadioML 2018.01A.

The networks keep the structure of the AMD Vitis AIE RadioML tutorial: seven stages of a
one-dimensional convolution followed by max pooling, then three dense layers. The options
set the width, the depth and the filter lengths:

  --filters F       convolution filters per layer (default 32)
  --dense D         dense hidden units (default 64)
  --kernels LIST    filter length of each of the 7 stages, comma-separated; odd sizes ('same'
                    padding). 0 drops that stage's convolution but keeps its pooling, so the
                    flattened vector, and dense_w16, keep their size.
  --tag NAME        write models, weights and plots under runs/NAME/

The networks of Chapter 4:

    python3 model/train.py --tag C4-24     --filters 24 --kernels 7,7,7,7,0,0,0
    python3 model/train.py --tag C3-24-K15 --filters 24 --kernels 15,15,11,0,0,0,0
    python3 model/train.py --tag C3-24-K31 --filters 24 --kernels 31,31,31,0,0,0,0

The 8-filter networks, narrow enough for every layer to take a single transform:

    python3 model/train.py --tag C3-8      --filters 8 --kernels 7,7,7,0,0,0,0
    python3 model/train.py --tag C3-8-K15  --filters 8 --kernels 15,15,11,0,0,0,0
    python3 model/train.py --tag C3-8-K31  --filters 8 --kernels 31,31,31,0,0,0,0
    python3 model/train.py --tag C2-8      --filters 8 --kernels 7,7,0,0,0,0,0
    python3 model/train.py --tag C2-8-K15  --filters 8 --kernels 15,15,0,0,0,0,0
    python3 model/train.py --tag C2-8-K31  --filters 8 --kernels 31,31,0,0,0,0,0
    python3 model/train.py --tag C4-8      --filters 8 --kernels 7,7,7,7,0,0,0

networks/<name>/ in this repository holds arch.json, models/best_model.keras and the
weights/*_f32.npy of each run, the files the rest of the flow reads.

Splits: the 80/20 train/test split is made on the full dataset, so the test frames are those
of eval.hdf5. --subsample thins only the training set, with a seeded generator, and early
stopping uses a validation set taken from the training set (--val-frac).

Dataset: set RADIOML_DATA to the folder holding GOLD_XYZ_OSC.0001_1024.hdf5 and
classes-fixed.json. X (19.5 GB) is never loaded whole: a Keras Sequence streams batches from
the HDF5 file, while Y and Z (about 240 MB) are loaded.

Outputs, under runs/<tag>/:
  arch.json                     the options above
  models/best_model.keras       best checkpoint (restored by early stopping)
  models/final_model.keras      model after training
  weights/<layer>_*_f32.npy     float weights and biases
  plots/                        training curves, accuracy against SNR, confusion matrix
"""

import os
import sys
import json
import math
import argparse

import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dense, Flatten


# ---------------------------------------------------------------------------
# 0. Arguments
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--subsample", type=int, default=4096,
                    help="TRAINING frames kept per class per SNR (max 4096). "
                         "The test split is unaffected.")
parser.add_argument("--filters", type=int, default=32)
parser.add_argument("--dense",   type=int, default=64)
parser.add_argument("--kernels", default="7,7,7,7,7,7,7",
                    help="kernel size per conv stage (7 stages); 0 = pool-only stage")
parser.add_argument("--tag", default=None, help="output under runs/<tag>/")
parser.add_argument("--val-frac", type=float, default=0.05,
                    help="fraction of training frames held out for early stopping")
parser.add_argument("--epochs",   type=int, default=100)
parser.add_argument("--patience", type=int, default=10)
args = parser.parse_args()

KERNELS = [int(k) for k in args.kernels.split(",")]
if len(KERNELS) != 7:
    sys.exit("--kernels needs 7 comma-separated values")
if KERNELS[0] == 0:
    sys.exit("the first stage must keep its convolution (it maps 2 IQ channels to F)")
if any(k and k % 2 == 0 for k in KERNELS):
    sys.exit("kernel sizes must be odd, for centred padding")

# ---------------------------------------------------------------------------
# 0. Paths & directories
# ---------------------------------------------------------------------------

if "RADIOML_DATA" not in os.environ:
    sys.exit(
        "ERROR: set RADIOML_DATA to the folder containing the dataset.\n"
        "  export RADIOML_DATA=/path/to/radioml/"
    )

DATA_DIR  = os.environ["RADIOML_DATA"]
H5_FILE   = os.path.join(DATA_DIR, "GOLD_XYZ_OSC.0001_1024.hdf5")
JSON_FILE = os.path.join(DATA_DIR, "classes-fixed.json")

for f in (H5_FILE, JSON_FILE):
    if not os.path.exists(f):
        sys.exit(f"ERROR: file not found: {f}")

OUT     = os.path.join("runs", args.tag) if args.tag else "."
MODELS  = os.path.join(OUT, "models")
WEIGHTS = os.path.join(OUT, "weights")
PLOTS   = os.path.join(OUT, "plots")
for d in (MODELS, WEIGHTS, PLOTS):
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------------------------
# Network architecture constants
# ---------------------------------------------------------------------------

CONV_FILTERS  = args.filters
DENSE_HIDDEN  = args.dense
N_CLASSES     = 24

# Seven max-pools always remain, so the signal ends at 1024 / 2^7 = 8 samples and the
# flattened vector is 8 x CONV_FILTERS whichever convolutions are dropped.
FLATTEN_SIZE  = 8 * CONV_FILTERS

# ---------------------------------------------------------------------------
# HDF5 streaming generator
# ---------------------------------------------------------------------------

class RadioMLSequence(keras.utils.Sequence):
    """
    Streams (X_batch, Y_batch) directly from the HDF5 file.
    X is never fully loaded - only one batch at a time lives in RAM.
    """

    def __init__(self, h5_path, indices, Y_full, batch_size, shuffle=True):
        super().__init__()
        self.h5_path    = h5_path
        self.indices    = np.array(indices, dtype=np.int64)
        self.Y_full     = Y_full
        self.batch_size = batch_size
        self.shuffle    = shuffle
        self._fh        = None
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.indices) / self.batch_size)

    def __getitem__(self, batch_num):
        batch_idx  = self.indices[
            batch_num * self.batch_size : (batch_num + 1) * self.batch_size
        ]
        sorted_idx = np.sort(batch_idx)
        if self._fh is None:
            self._fh = h5py.File(self.h5_path, "r")
        X_batch = self._fh["X"][sorted_idx].astype(np.float32)
        Y_batch = self.Y_full[sorted_idx]
        return X_batch, Y_batch

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __del__(self):
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass


def iter_batches(h5_path, indices, Y, Z, batch_size):
    with h5py.File(h5_path, "r") as fh:
        for start in range(0, len(indices), batch_size):
            idx     = np.sort(indices[start : start + batch_size])
            X_batch = fh["X"][idx].astype(np.float32)
            yield X_batch, Y[idx], Z[idx]

# ---------------------------------------------------------------------------
# 1. Load labels & SNR  (X stays on disk)
# ---------------------------------------------------------------------------

print("Loading labels and SNR (X stays on disk) ...")
with h5py.File(H5_FILE, "r") as fh:
    Y = fh["Y"][:]
    Z = fh["Z"][:]
    N_total = fh["X"].shape[0]
    print(f"  Dataset: {N_total:,} samples  "
          f"X shape per sample: {fh['X'].shape[1:]}  "
          f"(X not loaded into RAM)")

modulation_classes = json.load(open(JSON_FILE, "r"))
print(f"  Classes ({len(modulation_classes)}): {modulation_classes}")
print(f"  SNR range: {Z.min():.0f} - {Z.max():.0f} dB")

# ---------------------------------------------------------------------------
# 1b. Train / test split on the FULL dataset (the split eval.hdf5 holds the test part of)
# ---------------------------------------------------------------------------

all_idx = np.arange(N_total)
train_full, test_idx = train_test_split(all_idx, test_size=0.2, random_state=42)

rng = np.random.default_rng(42)
FRAMES_PER_CLASS_SNR = min(args.subsample, 4096)
if FRAMES_PER_CLASS_SNR < 4096:
    print(f"Thinning TRAINING set to {FRAMES_PER_CLASS_SNR} x 0.8 frames per class/SNR "
          "(test split untouched)")
    cls_tr = np.argmax(Y[train_full], axis=1)
    snr_tr = Z[train_full, 0]
    per    = int(round(FRAMES_PER_CLASS_SNR * 0.8))
    keep   = []
    for c in range(len(modulation_classes)):
        for snr in np.unique(snr_tr):
            cand = train_full[(cls_tr == c) & (snr_tr == snr)]
            keep.append(rng.choice(cand, min(per, len(cand)), replace=False))
    train_full = np.sort(np.concatenate(keep))

# validation for early stopping comes from TRAINING frames, never from the test split
train_idx, val_idx = train_test_split(train_full, test_size=args.val_frac, random_state=7)
print(f"  Train: {len(train_idx):,}   Val: {len(val_idx):,}   Test: {len(test_idx):,}")
np.savez(os.path.join(OUT, "split.npz"), train=train_idx, val=val_idx, test=test_idx)

# ---------------------------------------------------------------------------
# 2. Plot sample waveforms
# ---------------------------------------------------------------------------

snr_max   = Z.max()
n_classes = len(modulation_classes)

sample_indices = []
for idx in range(n_classes):
    candidates = np.where((np.argmax(Y, axis=1) == idx) & (Z[:, 0] == snr_max))[0]
    sample_indices.append(int(candidates[0]))

with h5py.File(H5_FILE, "r") as fh:
    samples = fh["X"][np.sort(sample_indices)]

order   = np.argsort(np.argsort(sample_indices))
samples = samples[order]

fig, axes = plt.subplots(6, 4, figsize=(18, 12))
axes = axes.flatten()
for idx, mod in enumerate(modulation_classes):
    axes[idx].plot(samples[idx, :, 0], label="I", linewidth=0.8)
    axes[idx].plot(samples[idx, :, 1], label="Q", linewidth=0.8)
    axes[idx].set_title(mod, fontsize=9)
    axes[idx].set_xlim(0, 1024)
    axes[idx].tick_params(labelsize=7)
axes[0].legend(fontsize=8)
fig.suptitle(f"Modulation types at SNR={snr_max:.0f} dB",
             fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOTS}/modulation_timedomain.png", dpi=120)
plt.close()
print(f"Saved {PLOTS}/modulation_timedomain.png")

Y_test = Y[test_idx]
Z_test = Z[test_idx]

BATCH_SIZE = 1024

train_seq = RadioMLSequence(H5_FILE, train_idx, Y, BATCH_SIZE, shuffle=True)
val_seq   = RadioMLSequence(H5_FILE, val_idx,   Y, BATCH_SIZE, shuffle=False)

# ---------------------------------------------------------------------------
# 4. Build model
# ---------------------------------------------------------------------------

print(f"\nBuilding model: {CONV_FILTERS} filters, kernels per stage {KERNELS}, "
      f"{DENSE_HIDDEN} dense hidden units")

POOL_NAMES = ["max_pool1d_w2", "max_pool1d_w4", "max_pool1d_w6", "max_pool1d_w8",
              "max_pool1d_w10", "max_pool1d_w12", "MaxPool1D_w14"]
CONV_NAMES = [f"conv1D_w{2*s + 1}" for s in range(7)]

inputs = keras.Input(shape=(1024, 2), name="input")
x = inputs
for s_, k in enumerate(KERNELS):
    if k:
        x = Conv1D(CONV_FILTERS, k, padding="same", activation="relu", name=CONV_NAMES[s_])(x)
    x = MaxPooling1D(2, 2, name=POOL_NAMES[s_])(x)
x = Flatten(name="flatten_w15")(x)                                         # 8 x F
x = Dense(DENSE_HIDDEN, activation="selu",    name="dense_w16")(x)
x = Dense(DENSE_HIDDEN, activation="selu",    name="dense_w17")(x)
outputs = Dense(N_CLASSES, activation="softmax", name="dense_w18")(x)

CONV_PRESENT = [CONV_NAMES[s_] for s_, k in enumerate(KERNELS) if k]
json.dump({"filters": CONV_FILTERS, "dense": DENSE_HIDDEN, "kernels": KERNELS,
           "conv_layers": CONV_PRESENT, "subsample": FRAMES_PER_CLASS_SNR,
           "val_frac": args.val_frac},
          open(os.path.join(OUT, "arch.json"), "w"), indent=2)

model = keras.Model(inputs=inputs, outputs=outputs)
model.compile(
    optimizer=keras.optimizers.RMSprop(learning_rate=0.0005),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()
print(f"  Total parameters: {model.count_params():,}")

# ---------------------------------------------------------------------------
# 5. Train
# ---------------------------------------------------------------------------

history = model.fit(
    train_seq,
    epochs=args.epochs,
    validation_data=val_seq,
    callbacks=[
        keras.callbacks.EarlyStopping(monitor="val_loss",
                                      restore_best_weights=True,
                                      patience=args.patience),
        keras.callbacks.ModelCheckpoint(f"{MODELS}/best_model.keras",
                                        monitor="val_loss",
                                        save_best_only=True,
                                        verbose=1),
    ],
    verbose=1,
)
model.save(f"{MODELS}/final_model.keras")
print(f"Saved {MODELS}/final_model.keras")

# ---------------------------------------------------------------------------
# 6. Training curves
# ---------------------------------------------------------------------------

epochs_ran = range(1, len(history.history["accuracy"]) + 1)

for (train_key, val_key), title, fname in [
    (("accuracy", "val_accuracy"), "Accuracy", "training_accuracy.png"),
    (("loss",     "val_loss"),     "Loss",     "training_loss.png"),
]:
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_ran, history.history[train_key], label="Train")
    plt.plot(epochs_ran, history.history[val_key],   label="Test")
    plt.xlabel("Epoch"); plt.ylabel(title)
    plt.title(f"Training vs Test {title}"); plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{PLOTS}/{fname}", dpi=120)
    plt.close()

print(f"Saved {PLOTS}/training_accuracy.png  plots/training_loss.png")

# ---------------------------------------------------------------------------
# 7. SNR accuracy
# ---------------------------------------------------------------------------

print("\nEvaluating accuracy per SNR ...")
# iter_batches SORTS each batch's indices (h5py needs sorted reads) and returns the labels
# and SNRs in that sorted order. Predictions must be paired with THOSE, not with
# Y[test_idx] / Z[test_idx] in test_idx's shuffled order -- mixing the two compared every
# prediction with another frame's label and gave a flat, chance-level (1/24) curve.
pred_l, true_l, z_l = [], [], []
for X_batch, Y_batch, Z_batch in iter_batches(H5_FILE, test_idx, Y, Z, BATCH_SIZE):
    pred_l.append(np.argmax(model.predict(X_batch, verbose=0), axis=1))
    true_l.append(np.argmax(Y_batch, axis=1))
    z_l.append(Z_batch[:, 0])
pred_all = np.concatenate(pred_l).astype(np.int32)
true_all = np.concatenate(true_l).astype(np.int32)
z_all    = np.concatenate(z_l)
snr_list = np.unique(z_all)
np.savez(os.path.join(OUT, "snr_accuracy_float.npz"), pred=pred_all, true=true_all, snr=z_all)

acc_arr = []
for snr in snr_list:
    mask = z_all == snr
    acc_arr.append(np.mean(pred_all[mask] == true_all[mask]))

plt.figure(figsize=(9, 5))
plt.plot(snr_list, acc_arr, "b-o", linewidth=1.8, markersize=5)
plt.xlabel("SNR (dB)"); plt.ylabel("Accuracy")
plt.title("SNR vs Correct Classification Probability")
plt.ylim(0, 1); plt.grid(True); plt.tight_layout()
plt.savefig(f"{PLOTS}/SNR_Accuracy.png", dpi=120); plt.close()
print(f"Saved {PLOTS}/SNR_Accuracy.png")

# ---------------------------------------------------------------------------
# 8. Confusion matrix  (SNR >= 0 dB)
# ---------------------------------------------------------------------------

print("\nBuilding confusion matrix (SNR >= 0 dB) ...")
pos_idx  = test_idx[Z[test_idx, 0] >= 0]      # selection by each frame's own SNR

conf     = np.zeros([N_CLASSES, N_CLASSES])
confnorm = np.zeros([N_CLASSES, N_CLASSES])

for X_batch, Y_batch, _ in iter_batches(H5_FILE, pos_idx, Y, Z, BATCH_SIZE):
    Y_hat = model.predict(X_batch, verbose=0)
    for p, t in zip(np.argmax(Y_hat, axis=1), np.argmax(Y_batch, axis=1)):
        conf[t, p] += 1

for i in range(N_CLASSES):
    if conf[i].sum() > 0:
        confnorm[i, :] = conf[i, :] / conf[i, :].sum()

fig, ax = plt.subplots(figsize=(14, 11))
sns.heatmap(confnorm, annot=True, fmt=".2f", linewidths=0.4,
            xticklabels=modulation_classes, yticklabels=modulation_classes,
            cmap="Blues", vmin=0, vmax=1, ax=ax)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
ax.set_title("Normalised Confusion Matrix (SNR >= 0 dB)", fontweight="bold")
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig(f"{PLOTS}/confusion_matrix.png", dpi=120); plt.close()
print(f"Saved {PLOTS}/confusion_matrix.png")

# ---------------------------------------------------------------------------
# 9. Export the float32 weights: the common starting point of the direct and FFT
#    quantisation, so the two differ only in how the convolution is computed
# ---------------------------------------------------------------------------

print("\n--- Exporting float32 weights ---")

for name in CONV_PRESENT + ["dense_w16", "dense_w17", "dense_w18"]:
    w, b = model.get_layer(name).get_weights()
    np.save(f"{WEIGHTS}/{name}_weights_f32.npy", w.astype(np.float32))
    np.save(f"{WEIGHTS}/{name}_bias_f32.npy",    b.astype(np.float32))
    print(f"  {name:15s}  kernel={w.shape}  bias={b.shape}")
print("\nDone.")
