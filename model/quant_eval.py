#!/usr/bin/env python3
"""
quant_eval.py -- float vs int16 DIRECT vs int16 all-FFT accuracy for a trained network.

    python3 model/quant_eval.py --run networks/C4-24 --out quant_C4-24

For one trained network (networks/<name>/, or runs/<tag>/ from train.py) it:
  1. quantises the float weights ONCE (per-tensor max, as gen_vectors.py does);
  2. calibrates on calib.hdf5: input scale, one output shift per layer
     (ceil(log2(max|acc|/32767)), as gen_vectors.py), and for the FFT path the per-layer
     HS/SF/SM/SI chain (from measured magnitudes, as gen_vectors.py) and block size;
  3. scores eval.hdf5 three ways, from those identical weights and scales:
       float   the trained Keras model
       direct  every conv as exact integer convolution in a 64-bit accumulator, then
               shift (round half away from zero, as the AIE kernel), bias, ReLU
       fft     every conv through overlap-save FFT in fixed point: forward FFT >> SF,
               pointwise * H >> SM, inverse FFT >> SI, each stage rounded and saturated
               to int16 -- then bias, ReLU
     Pooling and the dense layers are identical in the two int16 paths, so any difference
     between them is caused by how the convolutions are computed and nothing else.
  4. reports accuracy per SNR, and McNemar's test on direct vs fft, frame by frame.

--nfft chooses the transform of each layer: 'auto' the overlap-save block size with the
least work, a number for every layer, or 'full' a single block covering the whole input of
each layer (the smallest power of two >= T + K - 1), i.e. full convolution with no block
algorithm. --arith dsplib replaces the exact transforms, rounded once, with the stage-by-stage
fixed-point arithmetic of the DSP Library FFT (model/fft_fixed.py), whose rounding error grows
with the transform length; 'ideal' (default) keeps the exact transforms.

The direct path uses exact convolution, which the exact-edge kernels of the direct designs
also compute when a layer is split over several firings.
"""
import argparse, json, math, os
import numpy as np, h5py

import fft_fixed as FX

I16MIN, I16MAX = -32768, 32767
SELU_A, SELU_S = 1.6732632423543772, 1.0507009873554805

# ---------------------------------------------------------------- arithmetic helpers
def quantise_sym(a):
    m = float(np.abs(a).max()); s = m / 32767.0 if m > 0 else 1.0
    return np.clip(np.round(a / s), I16MIN, I16MAX).astype(np.int64), s

def act_shift(acc):
    m = float(np.abs(acc).max())
    return 0 if m <= 32767.0 else int(math.ceil(math.log2(m / 32767.0)))

def rshift_sym(acc, s):
    """acc / 2^s rounded half away from zero (AIE rounding_mode::symmetric_inf)."""
    if s == 0: return acc
    h = 1 << (s - 1)
    return np.where(acc >= 0, (acc + h) >> s, -((-acc + h) >> s))

sat = lambda a: np.clip(a, I16MIN, I16MAX)

def conv_acc(x, w):
    """x (N,T,Ci) int, w (K,Ci,Co) int -> exact correlation, centred 'same' padding."""
    N, T, _ = x.shape; K = w.shape[0]; p = K // 2
    xp = np.pad(x, ((0, 0), (p, p), (0, 0)))
    acc = np.zeros((N, T, w.shape[2]), np.int64)
    for k in range(K):
        acc += np.tensordot(xp[:, k:k + T, :], w[k], axes=([2], [0]))
    return acc

def maxpool(x):
    N, T, C = x.shape
    return x[:, :T // 2 * 2].reshape(N, T // 2, 2, C).max(axis=2)

# ---------------------------------------------------------------- FFT convolution
def fft_frames(x, K, NFFT, offset=None):
    """x (N,T,C) -> overlap-save blocks (N,NB,C,NFFT); block b covers x[bL-(K-1)//2 ...].
    offset (C,) is subtracted from EVERY sample, padding included (so padding becomes
    -offset, not 0). Then conv(x - offset) = conv(x) - offset * sum(w) exactly at every
    output, because every output's window lies wholly inside the shifted region."""
    N, T, C = x.shape; L = NFFT - (K - 1); NB = -(-T // L); nz = (K - 1) // 2
    xp = np.zeros((N, nz + NB * L + NFFT, C), x.dtype); xp[:, nz:nz + T] = x
    if offset is not None:
        xp = xp - offset[None, None, :]
    idx = (np.arange(NB)[:, None] * L + np.arange(NFFT)[None, :])       # (NB, NFFT)
    return xp[:, idx, :].transpose(0, 1, 3, 2), L, NB                   # (N,NB,C,NFFT)

def kernel_spectrum(w, NFFT):
    """w (K,Ci,Co) correlation taps -> H (Co,Ci,NFFT) of the reversed (convolution) taps."""
    K, Ci, Co = w.shape
    hp = np.zeros((Co, Ci, NFFT)); hp[:, :, :K] = w[::-1].transpose(2, 1, 0)
    return np.fft.fft(hp, axis=2)

def derive_fft(w_q, x_cal, NFFT, ACT, headroom, bits=16, offset=None):
    """HS/SF/SM/SI from measured magnitudes; None if SI<0.
    bits=32 models a cint32 FFT chain (DSPLib supports it): the spectra and products get
    16 more bits of range, so SF and SM shrink and the shift moves to the end (SI)."""
    LIM = 2 ** (bits - 1) - 1
    K = w_q.shape[0]
    H = kernel_spectrum(w_q, NFFT)
    HS = max(0, math.ceil(math.log2(np.abs(H).max() / 32767.0)))
    Hq = np.round(H / 2 ** HS)
    fr, L, NB = fft_frames(x_cal, K, NFFT, offset)
    X = np.fft.fft(fr, axis=3)
    SF = max(0, math.ceil(math.log2(np.abs(X).max() / LIM)))
    Xq = np.round(X / 2 ** SF)
    Y = np.einsum('nbcf,ocf->nbof', Xq, Hq, optimize=True)
    SM = max(0, math.ceil(math.log2(np.abs(Y).max() / LIM)) + headroom)
    SI = ACT + int(math.log2(NFFT)) - (HS + SF + SM)
    if SI < 0: return None
    return dict(NFFT=NFFT, HS=HS, SF=SF, SM=SM, SI=SI, Hq=Hq, L=L, NB=NB, LIM=LIM, bits=bits)

def _satcount(z, lim=I16MAX):
    return int(np.sum((np.abs(z.real) > lim) | (np.abs(z.imag) > lim)))

def fft_conv(x, sh, K, stats=None):
    """Fixed-point overlap-save convolution; returns acc already at the output scale.
    If `stats` is a dict, counts of values saturated at each stage are added to it.
    If sh carries a DC offset, the input is shifted by it and the exact correction
    (offset * sum of weights, at the output scale) is added back afterwards.
    sh["arith"] == "dsplib" computes the transforms as the DSP Library does."""
    if sh.get("arith", "ideal") == "dsplib":
        return fft_conv_dsplib(x, sh, K, stats)
    N, T, _ = x.shape
    fr, L, NB = fft_frames(x, K, sh["NFFT"], sh.get("dc"))
    X = np.fft.fft(fr, axis=3) / 2 ** sh["SF"]
    if stats is not None:
        stats["X_sat"] = stats.get("X_sat", 0) + _satcount(np.round(X), sh.get("LIM", I16MAX)); stats["X_n"] = stats.get("X_n", 0) + X.size
    L_ = sh.get("LIM", I16MAX); satw = lambda a: np.clip(a, -L_ - 1, L_)
    X = satw(np.round(X.real)) + 1j * satw(np.round(X.imag))
    # pointwise complex MAC over input channels, per bin: (N*NB, Ci) @ (Ci, Co) for each f
    Xf = X.transpose(3, 0, 1, 2).reshape(sh["NFFT"], N * NB, -1)
    Hf = sh["Hq"].transpose(2, 1, 0)                                    # (NFFT, Ci, Co)
    Y = np.matmul(Xf, Hf) / 2 ** sh["SM"]                               # (NFFT, N*NB, Co)
    if stats is not None:
        stats["Y_sat"] = stats.get("Y_sat", 0) + _satcount(np.round(Y), sh.get("LIM", I16MAX)); stats["Y_n"] = stats.get("Y_n", 0) + Y.size
    Y = satw(np.round(Y.real)) + 1j * satw(np.round(Y.imag))
    Y = Y.reshape(sh["NFFT"], N, NB, -1).transpose(1, 2, 3, 0)          # (N,NB,Co,NFFT)
    yr = np.round((np.fft.ifft(Y, axis=3) * sh["NFFT"] / 2 ** sh["SI"]).real)
    if stats is not None:
        stats["y_sat"] = stats.get("y_sat", 0) + int(np.sum(np.abs(yr) > I16MAX)); stats["y_n"] = stats.get("y_n", 0) + yr.size
    y = sat(yr)
    y = y[..., K - 1:K - 1 + L]                                          # save L per block
    y = y.transpose(0, 1, 3, 2).reshape(N, NB * L, -1)[:, :T].astype(np.int64)
    return y + sh["dc_corr"] if "dc_corr" in sh else y

def fft_conv_dsplib(x, sh, K, stats=None):
    """fft_conv in exact integer arithmetic: the forward and inverse transforms of the DSP
    Library (fft_fixed.DSPLIB, the shift of each inside its last stage), and the pointwise
    complex MAC of the kernels, rounded half away from zero by SM and saturated."""
    N, T, _ = x.shape; NFFT = sh["NFFT"]
    LIM = sh.get("LIM", I16MAX)
    fr, L, NB = fft_frames(x, K, NFFT, sh.get("dc"))
    fr = np.asarray(fr, dtype=np.int64)
    Xr, Xi = FX.fft_fixed(fr, np.zeros_like(fr), False, sh["SF"], lim=LIM, **FX.DSPLIB)
    if stats is not None:      # the transform saturates internally: count values at the limit
        stats["X_sat"] = stats.get("X_sat", 0) + int(np.sum((np.abs(Xr) >= LIM) | (np.abs(Xi) >= LIM)))
        stats["X_n"] = stats.get("X_n", 0) + Xr.size
    Hq = sh["Hq"]
    Hr = np.clip(Hq.real, I16MIN, I16MAX).astype(np.int64).transpose(2, 1, 0)    # (NFFT, Ci, Co)
    Hi = np.clip(Hq.imag, I16MIN, I16MAX).astype(np.int64).transpose(2, 1, 0)
    Xr = Xr.transpose(3, 0, 1, 2).reshape(NFFT, N * NB, -1)
    Xi = Xi.transpose(3, 0, 1, 2).reshape(NFFT, N * NB, -1)
    Yr = FX.srs(np.matmul(Xr, Hr) - np.matmul(Xi, Hi), sh["SM"], "sym")
    Yi = FX.srs(np.matmul(Xr, Hi) + np.matmul(Xi, Hr), sh["SM"], "sym")
    if stats is not None:
        stats["Y_sat"] = stats.get("Y_sat", 0) + int(np.sum((np.abs(Yr) > LIM) | (np.abs(Yi) > LIM)))
        stats["Y_n"] = stats.get("Y_n", 0) + Yr.size
    Yr, Yi = np.clip(Yr, -LIM - 1, LIM), np.clip(Yi, -LIM - 1, LIM)
    Yr = Yr.reshape(NFFT, N, NB, -1).transpose(1, 2, 3, 0)                       # (N,NB,Co,NFFT)
    Yi = Yi.reshape(NFFT, N, NB, -1).transpose(1, 2, 3, 0)
    yr, _ = FX.fft_fixed(Yr, Yi, True, sh["SI"], lim=I16MAX, **FX.DSPLIB)
    if stats is not None:
        stats["y_sat"] = stats.get("y_sat", 0) + int(np.sum(np.abs(yr) >= I16MAX))
        stats["y_n"] = stats.get("y_n", 0) + yr.size
    y = yr[..., K - 1:K - 1 + L]                                                 # save L per block
    y = y.transpose(0, 1, 3, 2).reshape(N, NB * L, -1)[:, :T].astype(np.int64)
    return y + sh["dc_corr"] if "dc_corr" in sh else y

# ---------------------------------------------------------------- network
def load_run(run):
    from tensorflow import keras
    model = keras.models.load_model(os.path.join(run, "models", "best_model.keras"))
    arch = json.load(open(os.path.join(run, "arch.json")))
    stages = []
    for s, K in enumerate(arch["kernels"]):
        if K:
            w, b = model.get_layer(f"conv1D_w{2*s+1}").get_weights()
            stages.append(dict(name=f"w{2*s+1}", K=K, w=w.astype(np.float64), b=b.astype(np.float64)))
        else:
            stages.append(dict(name=f"pool{s}", K=0))
    dense = [tuple(x.astype(np.float64) for x in model.get_layer(n).get_weights())
             for n in ("dense_w16", "dense_w17", "dense_w18")]
    return model, arch, stages, dense

def float_forward(stages, dense, X):
    """numpy float forward -- checks the weight extraction against Keras."""
    cur = X.astype(np.float64)
    for st in stages:
        if st["K"]:
            K = st["K"]; p = K // 2; T = cur.shape[1]
            xp = np.pad(cur, ((0, 0), (p, p), (0, 0)))
            acc = sum(np.tensordot(xp[:, k:k + T], st["w"][k], axes=([2], [0])) for k in range(K))
            cur = np.maximum(acc + st["b"], 0)
        cur = maxpool(cur)
    cur = cur.reshape(len(cur), -1)
    for i, (w, b) in enumerate(dense):
        z = cur @ w + b
        cur = z if i == 2 else np.where(z >= 0, SELU_S * z, SELU_S * SELU_A * (np.exp(np.minimum(z, 0)) - 1))
    return np.argmax(cur, axis=1)

def calibrate(stages, dense, Xc, nfft_policy, headroom, nfft_layer=None, wide=(), dc_remove=False):
    nfft_layer = nfft_layer or {}
    q_in, sc_in = quantise_sym(Xc)
    cur, prev = q_in, sc_in
    plan = []
    for st in stages:
        if not st["K"]:
            plan.append(dict(kind="pool")); cur = maxpool(cur); continue
        w_q, sc_w = quantise_sym(st["w"])
        acc = conv_acc(cur, w_q)
        ACT = act_shift(acc); sc_act = prev * sc_w * 2 ** ACT
        b_q = np.clip(np.round(st["b"] / sc_act), I16MIN, I16MAX).astype(np.int64)
        # FFT chain, calibrated on the same (direct-chain) activations the AIE flow uses
        T = cur.shape[1]; K = st["K"]
        if st["name"] in nfft_layer:
            cands = [nfft_layer[st["name"]]]
        elif nfft_policy == "full":
            # one block per channel: the whole input and the K - 1 samples of the filter
            cands = [1 << math.ceil(math.log2(T + K - 1))]
        elif nfft_policy == "auto":
            cands = sorted((nf for nf in (16, 32, 64, 128, 256) if nf >= 2 * K),
                           key=lambda nf: (-(-T // (nf - K + 1)) * nf, nf))
        else:
            cands = [int(nfft_policy)]
        dc = np.round(cur.reshape(-1, cur.shape[2]).mean(axis=0)).astype(np.int64) if dc_remove else None
        sh = None
        for nf in cands:
            sh = derive_fft(w_q, cur, nf, ACT, headroom, 32 if st["name"] in wide else 16, dc)
            if sh: break
        if sh is None:
            raise SystemExit(f"{st['name']}: no feasible FFT block size (SI < 0 for {cands})")
        if dc is not None:
            # conv(x - dc) = conv(x) - dc*sum(w): add dc*sum(w) back, at the output scale.
            # A per-output-channel constant -- in hardware it folds into the bias for free.
            corr = np.einsum('c,kco->o', dc, w_q)
            sh["dc"] = dc
            sh["dc_corr"] = rshift_sym(corr, ACT)
        plan.append(dict(kind="conv", name=st["name"], K=K, w_q=w_q, b_q=b_q, ACT=ACT, fft=sh,
                         T=T, IN=cur.shape[2]))
        cur = np.maximum(sat(rshift_sym(acc, ACT) + b_q), 0)
        cur = maxpool(cur); prev = sc_act
    cur = cur.reshape(len(cur), -1); dplan = []
    for i, (w, b) in enumerate(dense):
        w_q, sc_w = quantise_sym(w)
        acc = cur @ w_q; ACT = act_shift(acc); sc_act = prev * sc_w * 2 ** ACT
        b_q = np.clip(np.round(b / sc_act), I16MIN, I16MAX).astype(np.int64)
        dplan.append(dict(w_q=w_q, b_q=b_q, ACT=ACT, sc=sc_act))
        if i < 2:
            pre = sat((acc >> ACT) + b_q).astype(np.float64) * sc_act
            s = np.where(pre >= 0, SELU_S * pre, SELU_S * SELU_A * (np.exp(np.clip(pre, -20, 0)) - 1))
            cur = np.clip(np.round(s / sc_act), I16MIN, I16MAX).astype(np.int64)
        prev = sc_act
    return sc_in, plan, dplan

def int_forward(X, sc_in, plan, dplan, mode, rng=None):
    """mode: 'direct', 'fft' (every conv), 'fft:<layer>' (FFT in that layer only), or
    'noise:<layer>' -- DIRECT everywhere, but that layer's output gets random integer noise
    with the same standard deviation as the FFT path's error there (a control: does ANY
    perturbation of that size cost as much accuracy as FFT does?)."""
    only = mode.split(":", 1)[1] if mode.startswith("fft:") else None
    noisy = mode.split(":", 1)[1] if mode.startswith("noise:") else None
    cur = np.clip(np.round(X / sc_in), I16MIN, I16MAX).astype(np.int64)
    for p in plan:
        if p["kind"] == "conv":
            if mode == "direct" or noisy is not None or (only is not None and p["name"] != only):
                y = rshift_sym(conv_acc(cur, p["w_q"]), p["ACT"])
                if noisy == p["name"]:
                    y = y + np.round(rng.normal(0, p["err_std"], y.shape)).astype(np.int64)
            else:
                y = fft_conv(cur, p["fft"], p["K"])
            cur = np.maximum(sat(y + p["b_q"]), 0)
        cur = maxpool(cur)
    cur = cur.reshape(len(cur), -1)
    for i, d in enumerate(dplan):              # dense: identical in both int16 paths
        acc = cur @ d["w_q"]
        pre = sat((acc >> d["ACT"]) + d["b_q"])
        if i < 2:
            s = pre.astype(np.float64) * d["sc"]
            s = np.where(s >= 0, SELU_S * s, SELU_S * SELU_A * (np.exp(np.clip(s, -20, 0)) - 1))
            cur = np.clip(np.round(s / d["sc"]), I16MIN, I16MAX).astype(np.int64)
        else:
            return np.argmax(pre, axis=1)

def mcnemar_p(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    lp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)
          for i in range(k + 1)]
    m = max(lp)
    return min(1.0, 2 * math.exp(m) * sum(math.exp(v - m) for v in lp))

# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    D = os.environ.get("RADIOML_DATA", ".")
    ap.add_argument("--calib", default=os.path.join(D, "calib.hdf5"))
    ap.add_argument("--eval", default=os.path.join(D, "eval.hdf5"))
    ap.add_argument("--nfft", default="auto",
                    help="'auto' (overlap-save, per layer), 'full' (one block covering each "
                         "layer's input) or a fixed size")
    ap.add_argument("--arith", choices=("ideal", "dsplib"), default="ideal",
                    help="transforms exact and rounded once (ideal), or with the stage-by-stage "
                         "fixed-point arithmetic of the DSP Library (dsplib)")
    ap.add_argument("--headroom", type=int, default=0, help="extra bits on SM")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out", default=None)
    ap.add_argument("--nfft-layer", action="append", default=[], metavar="LAYER=NFFT",
                    help="force one layer's block size, e.g. --nfft-layer w7=64 (repeatable)")
    ap.add_argument("--cint32-layer", action="append", default=[], metavar="LAYER",
                    help="model that layer's FFT chain in cint32 instead of cint16 (repeatable; "
                         "'all' for every convolution)")
    ap.add_argument("--dc-remove", action="store_true",
                    help="subtract each FFT layer's per-channel input mean before the transform "
                         "(padding becomes -mean) and fold the exact correction into the bias")
    ap.add_argument("--diag", type=int, default=0, metavar="N",
                    help="per-layer diagnostics on the first N eval frames: FFT vs direct error "
                         "and saturation at each FFT stage, each layer fed the SAME input")
    ap.add_argument("--noise-control", action="store_true",
                    help="for each conv layer, score DIRECT with random noise matching the FFT "
                         "error's standard deviation in that layer")
    ap.add_argument("--attribute", action="store_true",
                    help="also score FFT in ONE layer at a time, to find which layer costs accuracy")
    a = ap.parse_args()
    tag = os.path.basename(a.run.rstrip("/")); out = a.out or f"quant_{tag}"

    model, arch, stages, dense = load_run(a.run)
    with h5py.File(a.calib, "r") as f: Xc = f["X"][:].astype(np.float64)
    with h5py.File(a.eval, "r") as f:
        Xe = f["X"][:].astype(np.float32); ye = np.argmax(f["Y"][:], 1); ze = f["Z"][:, 0]

    # weight-extraction check: numpy float forward must agree with Keras
    k_pred = np.argmax(model.predict(Xe[:64], verbose=0), 1)
    n_pred = float_forward(stages, dense, Xe[:64])
    agree = np.mean(k_pred == n_pred)
    print(f"numpy float forward vs Keras on 64 frames: {100*agree:.1f}% argmax agreement")
    if agree < 0.95:
        raise SystemExit("weight extraction or layout mismatch -- stopping before scoring")

    nfl = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.nfft_layer}
    conv_names = [st["name"] for st in stages if st["K"]]
    wide = set(conv_names) if "all" in a.cint32_layer else set(a.cint32_layer)
    sc_in, plan, dplan = calibrate(stages, dense, Xc, a.nfft, a.headroom, nfl, wide, a.dc_remove)
    for p in plan:
        if p["kind"] == "conv":
            p["fft"]["arith"] = a.arith
    print(f"\ncalibrated on {len(Xc)} frames; per-layer plan (transforms: {a.arith}):")
    for p in plan:
        if p["kind"] == "conv":
            f_ = p["fft"]
            print(f"  {p['name']:>4s}  K={p['K']:<2d} T={p['T']:<5d} ACT_SHIFT={p['ACT']:<2d}  "
                  f"NFFT={f_['NFFT']:<3d} blocks={f_['NB']:<3d} HS={f_['HS']} SF={f_['SF']} "
                  f"SM={f_['SM']} SI={f_['SI']}  cint{f_['bits']}" + ("  DC removed" if "dc" in f_ else ""))

    if a.diag:
        # Each layer gets the DIRECT chain's input, so errors don't compound: this isolates
        # what the FFT path does to that one layer. Rounding shows as a small, broad error;
        # saturation as nonzero sat counts and large errors on few values.
        print(f"\nper-layer diagnostics on {a.diag} eval frames (each layer fed the direct-chain input):")
        print(f"  {'layer':>5s} {'NFFT':>5s} {'SI':>3s} {'range':>7s} {'max err':>8s} {'mean err':>9s} "
              f"{'>4 LSB':>7s}   saturated: X / Y / y")
        cur = np.clip(np.round(Xe[:a.diag].astype(np.float64) / sc_in), I16MIN, I16MAX).astype(np.int64)
        diag = {}
        for p in plan:
            if p["kind"] == "conv":
                yd = rshift_sym(conv_acc(cur, p["w_q"]), p["ACT"])
                stt = {}
                yf = fft_conv(cur, p["fft"], p["K"], stt)
                od = np.maximum(sat(yd + p["b_q"]), 0); of = np.maximum(sat(yf + p["b_q"]), 0)
                e = np.abs(od - of); live = od > 0
                d_ = dict(range=int(od.max()), max_err=int(e.max()), mean_err_live=float(e[live].mean()) if live.any() else 0.0,
                          frac_gt4=float(np.mean(e > 4)),
                          X_sat=stt["X_sat"] / stt["X_n"], Y_sat=stt["Y_sat"] / stt["Y_n"], y_sat=stt["y_sat"] / stt["y_n"])
                diag[p["name"]] = d_
                print(f"  {p['name']:>5s} {p['fft']['NFFT']:>5d} {p['fft']['SI']:>3d} {d_['range']:>7d} {d_['max_err']:>8d} "
                      f"{d_['mean_err_live']:>9.2f} {100*d_['frac_gt4']:>6.2f}%   "
                      f"{100*d_['X_sat']:.3f}% / {100*d_['Y_sat']:.3f}% / {100*d_['y_sat']:.3f}%")
                cur = od
            cur = maxpool(cur)
        json.dump(diag, open(out + "_diag.json", "w"), indent=2)

    preds = {"float": np.argmax(model.predict(Xe, batch_size=512, verbose=0), 1)}
    if a.noise_control:
        # FFT-vs-direct error per layer, on calibration frames with the direct chain's input,
        # measured BEFORE bias/ReLU so it is the convolution's error alone
        cur = np.clip(np.round(Xc / sc_in), I16MIN, I16MAX).astype(np.int64)
        print("\nFFT error per layer (calibration frames), used as the noise level:")
        for p in plan:
            if p["kind"] == "conv":
                yd = rshift_sym(conv_acc(cur, p["w_q"]), p["ACT"])
                e = (fft_conv(cur, p["fft"], p["K"]) - yd).astype(np.float64)
                p["err_std"] = float(e.std())
                print(f"  {p['name']:>4s}: std {e.std():.3f} LSB, mean {e.mean():+.3f}, "
                      f"max |err| {np.abs(e).max():.0f}, output range {np.abs(yd).max()}")
                cur = maxpool(np.maximum(sat(yd + p["b_q"]), 0))
            else:
                cur = maxpool(cur)
    modes = ["direct", "fft"]
    if a.noise_control:
        modes += [f"noise:{p['name']}" for p in plan if p["kind"] == "conv"]
    if a.attribute:
        modes += [f"fft:{p['name']}" for p in plan if p["kind"] == "conv"]
    for mode in modes:
        nrng = np.random.default_rng(0)
        p_ = [int_forward(Xe[i:i + a.batch].astype(np.float64), sc_in, plan, dplan, mode, nrng)
              for i in range(0, len(Xe), a.batch)]
        preds[mode] = np.concatenate(p_)

    snrs = np.unique(ze)
    res = {"run": a.run, "arch": arch, "snr": snrs.tolist(), "frames": int(len(ye)), "modes": {},
           "nfft": a.nfft, "arith": a.arith, "cint32": sorted(wide)}
    print(f"\n{'mode':<10s} {'overall':>8s} {'SNR>=0':>8s}  (fft:<layer> = FFT in that layer only; "
          f"noise:<layer> = direct + matched random noise there)")
    for m, p in preds.items():
        acc = [float(np.mean(p[ze == s] == ye[ze == s])) for s in snrs]
        res["modes"][m] = dict(acc=acc, overall=float(np.mean(p == ye)),
                               high=float(np.mean(p[ze >= 0] == ye[ze >= 0])))
        extra = ""
        if m.startswith("fft:") or m.startswith("noise:"):
            rm = p == ye; rdd = preds["direct"] == ye
            bb, cc = int(np.sum(rdd & ~rm)), int(np.sum(~rdd & rm))
            extra = f"   vs direct: {100*(res['modes'][m]['overall']-res['modes']['direct']['overall']):+.2f} pts, McNemar p={mcnemar_p(bb, cc):.2g}"
        print(f"{m:<10s} {100*res['modes'][m]['overall']:>7.2f}% {100*res['modes'][m]['high']:>7.2f}%{extra}")
    rd, rf = preds["direct"] == ye, preds["fft"] == ye
    b, c = int(np.sum(rd & ~rf)), int(np.sum(~rd & rf))
    res["mcnemar"] = dict(only_direct_right=b, only_fft_right=c, p=mcnemar_p(b, c),
                          agreement=float(np.mean(preds["direct"] == preds["fft"])))
    print(f"\ndirect vs fft: only direct right {b}, only fft right {c}, McNemar p = "
          f"{res['mcnemar']['p']:.3g}; predictions agree on {100*res['mcnemar']['agreement']:.2f}%")
    res["plan"] = [{k: v for k, v in p.items() if k in ("name", "K", "T", "ACT")} |
                   ({k: p["fft"][k] for k in ("NFFT", "NB", "HS", "SF", "SM", "SI", "bits")} if p["kind"] == "conv" else {})
                   for p in plan if p["kind"] == "conv"]
    json.dump(res, open(out + ".json", "w"), indent=2)
    np.savez(out + "_preds.npz", **preds, true=ye, snr=ze)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, st in (("float", "--"), ("direct", "-"), ("fft", "-")):   # per-layer modes: see the JSON
        ax.plot(snrs, res["modes"][m]["acc"], st, marker="o", ms=3,
                label=f"{m} ({100*res['modes'][m]['overall']:.1f}%)")
    ax.set_title(f"{tag}: float vs int16 direct vs int16 all-FFT")
    ax.set_xlabel("SNR (dB)"); ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1)
    ax.grid(alpha=0.3); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(out + ".png", dpi=200); fig.savefig(out + ".pdf")
    print(f"wrote {out}.png / .pdf / .json / _preds.npz")