#!/usr/bin/env python3
"""
compare_radioml_top.py -- AIE network output against three references.

    python3 ../../../analysis/compare_radioml_top.py              # x86sim, direct design
    python3 ../../../analysis/compare_radioml_top.py --got aiesimulator_output/data/data_o.txt
    python3 ../../../analysis/compare_radioml_top.py --impl fft   # FFT design

Run in a design folder (make x86all runs it).

References, from tightest to loosest:
  1. the numpy int16 model of the SAME implementation (data/pred_direct.txt or
     pred_fft.txt, written by gen_vectors.py). The AIE output should agree with it
     almost exactly: the only intended difference is that the dense layers read lookup tables
     where the model evaluates them in floating point, which can flip an occasional
     borderline frame. Anything more points at wiring, layout or RTPs.
  2. the float model (golden data/data_o.txt). The int16 network itself differs from float
     on some frames (gen_vectors.py prints how many), so this is looser.
  3. the true labels of the calibration frames (via data/calib.json). A sanity check only:
     these frames span every SNR, including -20 dB where even float is at chance.

The numpy FFT model is close to DSPLib but not bit-exact (rounding inside the transforms
differs), and at negative SNR the network is near chance, so tiny differences flip frames
there. Agreement is therefore reported for SNR >= 0 dB separately: that is the number that
should be ~100%. Mismatches are judged borderline by the FLOAT model's top-1/top-2 margin.

ARGMAX agreement is the metric that matters. Element-wise equality against the float
golden is reported too but is not a gate: softmax amplifies small logit differences
without changing the prediction.
"""
import argparse, json, os, re
import numpy as np

NCLASS = 24

def load(path):
    vals = [int(t) for ln in open(path) if not re.match(r'^(T |TLAST)', ln) for t in ln.split()]
    a = np.array(vals, dtype=np.int64)
    if a.size % NCLASS:
        raise SystemExit(f"{path}: {a.size} values, not a multiple of {NCLASS}")
    return a.reshape(-1, NCLASS)

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="data/data_o.txt", help="float golden from gen_vectors.py")
ap.add_argument("--got", default="x86simulator_output/data/data_o.txt")
ap.add_argument("--impl", choices=("direct", "fft"), default="direct",
                help="which numpy int16 model this build implements")
a = ap.parse_args()

X = load(a.got); G = load(a.ref); n = len(X)
if len(G) < n: raise SystemExit(f"golden has only {len(G)} inferences, output has {n}")
G = G[:n]; ps = X.argmax(1)
print(f"inferences compared: {n}   (golden holds {len(load(a.ref))}; the first {n} are used)\n")

def line(label, ref, note=""):
    m = ps == ref
    band = ""
    if hi is not None and hi.any():
        band = f"   {int(m[hi].sum()):>4d}/{int(hi.sum())} ({100*m[hi].mean():5.1f}%)"
    print(f"  {label:<34s} {m.sum():>4d}/{n}  ({100*m.mean():5.1f}%){band}{note}")
    return m

z = None
if os.path.exists("data/calib.json"):
    import h5py
    with h5py.File(os.path.expandvars(json.load(open("data/calib.json"))["subset"]), "r") as f:
        z = f["Z"][:n, 0]
hi = (z >= 0) if z is not None else None

print("ARGMAX AGREEMENT" + ("                               all frames    SNR >= 0 dB" if hi is not None else ""))
mp = os.path.join("data", f"pred_{a.impl}.txt")
m_model = None
if os.path.exists(mp):
    pm = np.loadtxt(mp).astype(int)[:n]
    m_model = line(f"vs numpy int16 {a.impl} model", pm, "   <- the tight check")
else:
    print(f"  (no {mp}: rerun gen_vectors.py{' --fft' if a.impl == 'fft' else ''} to get the tight check)")
pg = G.argmax(1)
line("vs float golden", pg)

cal = "data/calib.json"
if os.path.exists(cal):
    import h5py
    c = json.load(open(cal))
    with h5py.File(os.path.expandvars(c["subset"]), "r") as f:
        y = np.argmax(f["Y"][:n], 1); z = f["Z"][:n, 0]
    hi = z >= 0
    print(f"\nACCURACY against true labels (sanity only: {n} frames across all SNRs)")
    print(f"  AIE output      {np.sum(ps == y):>4d}/{n}   SNR >= 0 dB: {np.sum((ps == y) & hi)}/{hi.sum()}")
    print(f"  float model     {np.sum(pg == y):>4d}/{n}   SNR >= 0 dB: {np.sum((pg == y) & hi)}/{hi.sum()}")
    if m_model is not None:
        print(f"  int16 model     {np.sum(pm == y):>4d}/{n}   SNR >= 0 dB: {np.sum((pm == y) & hi)}/{hi.sum()}")

elem = G == X
print(f"\nelements equal to the float golden: {elem.sum()}/{elem.size} ({100*elem.mean():.1f}%) -- not a gate")
sat_g = ((G == 32767).sum(1) == 1).sum(); sat_x = ((X == 32767).sum(1) == 1).sum()
print(f"fully-saturated rows: golden {sat_g}/{n}, output {sat_x}/{n}")

if m_model is not None and not m_model.all():
    bad = np.where(~m_model)[0]
    print(f"\n{len(bad)} frame(s) differ from the int16 model: {bad[:20].tolist()}{' ...' if len(bad) > 20 else ''}")
    for i in bad[:8]:
        g = np.sort(G[i])[::-1]
        snr = f"{int(z[i]):>4d} dB" if z is not None else "   ?"
        print(f"  inf {i:>3d} at {snr}: AIE {ps[i]:>2d}, model {pm[i]:>2d}, float {pg[i]:>2d}   "
              f"float margin {100*(g[0]-g[1])/max(g[0],1):5.1f}%")
    close = sum(1 for i in bad if (np.sort(G[i])[-1] - np.sort(G[i])[-2]) < 0.3 * max(np.sort(G[i])[-1], 1))
    low = sum(1 for i in bad if z is not None and z[i] < 0)
    print(f"  {low} of {len(bad)} at negative SNR; {close} with a float top-1/top-2 margin under 30% (borderline)")
    bad_hi = [int(i) for i in bad if z is not None and z[i] >= 0 and
              (np.sort(G[i])[-1] - np.sort(G[i])[-2]) >= 0.3 * max(np.sort(G[i])[-1], 1)]
    if bad_hi:
        print(f"  CONFIDENT frames at SNR >= 0 disagree: {bad_hi} -- check wiring, layouts and RTP loading")
elif m_model is not None:
    print("\nevery frame agrees with the int16 model")