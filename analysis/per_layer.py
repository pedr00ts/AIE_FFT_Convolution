#!/usr/bin/env python3
"""per_layer.py -- FFT kernels against the integer model, one layer at a time.

    python3 analysis/per_layer.py --run networks/C3-24-K15 --tree /tmp/x86chk --frames /tmp/x86chk/data/data_iq.txt \
        [--nfft 64 ...the calibration options of the quant_eval.py run]

Inputs
  --frames    the x86sim input (int16, interleaved I/Q, 2,048 per frame)
  --tree      the tapped copy of the design (add_taps.py, then make x86all): x86simulator_output/data/tap_wN.txt (from add_taps.py),
              radioml_top_graph.h (chunking of each layer's output) and data/wN_fft_shifts.h
Every layer is fed the KERNELS' OWN input (the frames for w1, maxpool of the previous tap after
that), so each layer's error is its own and does not include the layers before it. For each
layer three outputs are compared, all after bias and ReLU, as the tap sees them:
  exact   direct convolution with the hardware's rounding (rshift_sym), the reference
  model   quant_eval's fixed-point FFT path with the HARDWARE's shift constants
  kernel  the x86sim tap (identical to the board, step 1)
Reported per layer: kernel-exact and model-exact error (mean |e|, mean signed e = bias, max,
share above 4 LSB) and kernel-model; then the kernel's mean signed error by position inside an
overlap-save block and by channel, the two patterns that point at a specific stage.
"""
import argparse, glob, math, os, re, sys
import numpy as np, h5py

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
import quant_eval as Q   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--tree", required=True)
ap.add_argument("--frames", required=True)
D = os.environ.get("RADIOML_DATA", ".")
ap.add_argument("--calib", default=os.path.join(D, "calib.hdf5"))
ap.add_argument("--nfft", default="auto")
ap.add_argument("--headroom", type=int, default=0)
ap.add_argument("--nfft-layer", action="append", default=[])
a = ap.parse_args()

# ---- model plan (weights, ACT, biases) exactly as quant_eval builds it
model, arch, stages, dense = Q.load_run(a.run)
with h5py.File(a.calib, "r") as f:
    Xc = f["X"][:].astype(np.float64)
nfl = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.nfft_layer}
sc_in, plan, dplan = Q.calibrate(stages, dense, Xc, a.nfft, a.headroom, nfl)
convs = [p for p in plan if p["kind"] == "conv"]

# ---- hardware constants and output chunking from the tree
g = open(os.path.join(a.tree, "radioml_top_graph.h")).read()
chunks = {int(m.group(6)): int(m.group(5)) for m in re.finditer(
    r"fft_save_regroup_graph<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*\w+\s*,\s*(\d+)\s*,\s*(\d+)[^>]*>\s*sav_w(\d+)", g)}


def hw_shifts(n):
    p = os.path.join(a.tree, "data", f"w{n}_fft_shifts.h")
    if not os.path.exists(p):
        return {}
    t = open(p).read()
    return {k: int(v) for k, v in re.findall(rf"\b(NFFT|HS|SF|SM|SI)_W{n}\b\D*?(\d+)", t)}


def load_vals(p):
    return np.array([int(t) for ln in open(p) if not ln.startswith(("T ", "TLAST")) for t in ln.split()],
                    dtype=np.int64)


def stats(e):
    e = e.astype(np.float64)
    return f"mean|e| {np.abs(e).mean():6.3f}  bias {e.mean():+7.3f}  max {np.abs(e).max():6.0f}  >4 LSB {100*np.mean(np.abs(e) > 4):6.2f}%"


fr = load_vals(a.frames)
N = fr.size // 2048
cur = fr[: N * 2048].reshape(N, 1024, 2)          # (N, T, C): interleaved I/Q, as quant_eval
print(f"{N} frames from {a.frames}\n")

for p in convs:
    n = int(p["name"][1:])
    tap = os.path.join(a.tree, "x86simulator_output", "data", f"tap_w{n}.txt")
    if not os.path.exists(tap):
        print(f"w{n}: no {tap} -- stop"); break
    sh = dict(p["fft"])
    hw = hw_shifts(n)
    diff = {k: (sh.get(k), v) for k, v in hw.items() if sh.get(k) != v}
    if diff:
        print(f"w{n}: model shifts differ from the hardware header {diff}; using the hardware's")
        sh.update(hw)
        if "HS" in diff or "NFFT" in diff:
            sh["Hq"] = np.round(Q.kernel_spectrum(p["w_q"], sh["NFFT"]) / 2 ** sh["HS"])
    T, Cout = cur.shape[1], p["w_q"].shape[2]
    nch = chunks.get(n)
    v = load_vals(tap)
    if nch is None or v.size < N * T * Cout:
        print(f"w{n}: tap has {v.size} values, need {N*T*Cout} (chunks {nch}) -- stop"); break
    kern = v[: N * T * Cout].reshape(N, nch, Cout, T // nch).transpose(0, 2, 1, 3).reshape(N, Cout, T).transpose(0, 2, 1)

    exact = np.maximum(Q.sat(Q.rshift_sym(Q.conv_acc(cur, p["w_q"]), p["ACT"]) + p["b_q"]), 0)
    mdl = np.maximum(Q.sat(Q.fft_conv(cur, sh, p["K"]) + p["b_q"]), 0)
    print(f"== w{n}  K={p['K']}  T={T}  Cin={cur.shape[2]}  Cout={Cout}  NFFT={sh['NFFT']} HS={sh['HS']} "
          f"SF={sh['SF']} SM={sh['SM']} SI={sh['SI']}  (output range {int(exact.max())})")
    print(f"   kernel - exact : {stats(kern - exact)}")
    print(f"   model  - exact : {stats(mdl - exact)}")
    print(f"   kernel - model : {stats(kern - mdl)}")
    L = sh["NFFT"] - (p["K"] - 1)
    e = (kern - exact).astype(np.float64)
    pos = np.arange(T) % L
    bp = np.array([e[:, pos == i, :].mean() for i in range(L)])
    worst = np.argsort(-np.abs(bp))[:5]
    print(f"   kernel bias by position in block (L={L}): first {bp[0]:+.2f}, last {bp[-1]:+.2f}, "
          f"middle {bp[L//2]:+.2f}; largest at " + ", ".join(f"{i}:{bp[i]:+.2f}" for i in sorted(worst)))
    bc = e.mean(axis=(0, 1))
    print(f"   kernel bias by channel: min {bc.min():+.2f} (ch {bc.argmin()}), max {bc.max():+.2f} (ch {bc.argmax()}), "
          f"spread {bc.std():.2f}")
    m_bp = np.array([(mdl - exact)[:, pos == i, :].mean() for i in range(L)])
    print(f"   model  bias by position: first {m_bp[0]:+.2f}, last {m_bp[-1]:+.2f}, middle {m_bp[L//2]:+.2f}\n")
    cur = Q.maxpool(kern)                       # next layer gets the kernels' own output