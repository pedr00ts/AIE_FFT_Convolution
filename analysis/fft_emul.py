#!/usr/bin/env python3
"""fft_emul.py -- does fixed-point FFT arithmetic explain the FFT kernels' extra error?

    python3 analysis/fft_emul.py --run networks/C3-24-K15 --tree /tmp/x86chk --frames /tmp/x86chk/data/data_iq.txt --nfft 64

Same inputs as per_layer.py (the tapped copy of a design). quant_eval's FFT path computes an exact
float FFT and rounds once per step. The DSPLib FFT (fft_ifft_dit_1ch, cint16 data) instead
works in stages: cint16 twiddles, cint32 intermediate data, a shift-and-round after every
stage's twiddle products, and the TP_SHIFT plus saturation to cint16 in the last stage. This
script emulates that in exact integer arithmetic for a grid of the details the documentation
leaves open, runs each layer's whole FFT path (forward FFT >> SF, pointwise MAC >> SM, inverse
FFT >> SI, discard, bias, ReLU) on the kernels' own input, and compares with the x86sim taps
VALUE FOR VALUE:
  radix        2 (log2 N stages) or 4 (log4 N stages), one rounding per stage output
  rnd          rounding of every shift: floor, half_up (round half towards +inf),
               sym (half away from zero), even (half to even)
  pw_rnd       rounding of the pointwise kernel's to_vector(SM) (the core's rounding mode)
  tw           twiddle scale: 32767*w, or 32768*w saturated to 32767
  internal     c32: cint32 between stages, TP_SHIFT in the last stage (documented scheme);
               c16: shift spread over the stages, cint16 saturation after each
A configuration that matches the hardware gives a large share of IDENTICAL values and an
error-vs-exact distribution equal to the kernel's (per_layer.py: w1 mean 1.13, 8.0% > 4 LSB).
"""
import argparse, itertools, os, re, sys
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
ap.add_argument("--top", type=int, default=6, help="configurations listed per layer")
ap.add_argument("--ablate", action="store_true",
                help="skip the search; take the matching configuration (radix 2, c32, rnd sym, pw floor, "
                     "tw 32768) and switch ONE detail at a time back to the model's idealisation, to see "
                     "which detail carries the extra error")
a = ap.parse_args()

I16 = (-32768, 32767)

# The fixed-point transforms live in model/fft_fixed.py, shared with quant_eval.py --arith dsplib.
from fft_fixed import srs, sat16, fft_fixed, float_fft   # noqa: E402


def layer_path(xin, p, sh, radix, rnd, pw_rnd, tw, internal, fwd_float=False, inv_float=False):
    """xin (N,T,C) int -> (N,T,Cout) after bias and ReLU, through the emulated FFT path."""
    K, NFFT = p["K"], sh["NFFT"]
    fr, L, NB = Q.fft_frames(xin, K, NFFT)                         # (N,NB,C,NFFT) int
    fr = fr.astype(np.int64)
    if fwd_float:
        Xr, Xi = float_fft(fr, np.zeros_like(fr), False, sh["SF"])
    else:
        Xr, Xi = fft_fixed(fr, np.zeros_like(fr), False, sh["SF"], radix, rnd, tw, internal)
    Hr = np.clip(sh["Hq"].real, *I16).astype(np.int64); Hi = np.clip(sh["Hq"].imag, *I16).astype(np.int64)  # (Co,Ci,F)
    Yr = np.einsum("nbcf,ocf->nbof", Xr, Hr) - np.einsum("nbcf,ocf->nbof", Xi, Hi)
    Yi = np.einsum("nbcf,ocf->nbof", Xr, Hi) + np.einsum("nbcf,ocf->nbof", Xi, Hr)
    Yr, Yi = sat16(srs(Yr, sh["SM"], pw_rnd)), sat16(srs(Yi, sh["SM"], pw_rnd))
    if inv_float:
        yr, _ = float_fft(Yr, Yi, True, sh["SI"])
    else:
        yr, _ = fft_fixed(Yr, Yi, True, sh["SI"], radix, rnd, tw, internal)
    N, T = xin.shape[0], xin.shape[1]
    y = yr[..., K - 1:K - 1 + L].transpose(0, 1, 3, 2).reshape(N, NB * L, -1)[:, :T]
    return np.maximum(Q.sat(y + p["b_q"]), 0)


# ------------------------------------------------------------------ data (as per_layer.py)
model, arch, stages, dense = Q.load_run(a.run)
with h5py.File(a.calib, "r") as f:
    Xc = f["X"][:].astype(np.float64)
nfl = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.nfft_layer}
sc_in, plan, dplan = Q.calibrate(stages, dense, Xc, a.nfft, a.headroom, nfl)
g = open(os.path.join(a.tree, "radioml_top_graph.h")).read()
chunks = {int(m.group(6)): int(m.group(5)) for m in re.finditer(
    r"fft_save_regroup_graph<\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*\w+\s*,\s*(\d+)\s*,\s*(\d+)[^>]*>\s*sav_w(\d+)", g)}


def hw_shifts(n):
    p = os.path.join(a.tree, "data", f"w{n}_fft_shifts.h")
    t = open(p).read() if os.path.exists(p) else ""
    return {k: int(v) for k, v in re.findall(rf"\b(NFFT|HS|SF|SM|SI)_W{n}\b\D*?(\d+)", t)}


def load_vals(p):
    return np.array([int(t) for ln in open(p) if not ln.startswith(("T ", "TLAST")) for t in ln.split()], dtype=np.int64)


def stats(e):
    e = e.astype(np.float64)
    return f"mean|e| {np.abs(e).mean():5.3f}  >4 LSB {100*np.mean(np.abs(e) > 4):5.2f}%  max {np.abs(e).max():4.0f}"


fr = load_vals(a.frames); N = fr.size // 2048
cur = fr[: N * 2048].reshape(N, 1024, 2)
grid = list(itertools.product((2, 4), ("floor", "half_up", "sym", "even"), ("floor", "half_up", "sym"), ("32767", "32768"), ("c32", "c16")))
print(f"{N} frames; {len(grid)} configurations per layer\n")

for p in [p for p in plan if p["kind"] == "conv"]:
    n = int(p["name"][1:])
    tap = os.path.join(a.tree, "x86simulator_output", "data", f"tap_w{n}.txt")
    if not os.path.exists(tap):
        print(f"w{n}: no tap"); break
    sh = dict(p["fft"]); sh.update(hw_shifts(n))
    sh["Hq"] = np.round(Q.kernel_spectrum(p["w_q"], sh["NFFT"]) / 2 ** sh["HS"])
    T, Co = cur.shape[1], p["w_q"].shape[2]; nch = chunks[n]
    kern = load_vals(tap)[: N * T * Co].reshape(N, nch, Co, T // nch).transpose(0, 2, 1, 3).reshape(N, Co, T).transpose(0, 2, 1)
    exact = np.maximum(Q.sat(Q.rshift_sym(Q.conv_acc(cur, p["w_q"]), p["ACT"]) + p["b_q"]), 0)
    mdl = np.maximum(Q.sat(Q.fft_conv(cur, sh, p["K"]) + p["b_q"]), 0)
    nz = (kern > 0) | (mdl > 0)                     # ignore values both ReLUs zero
    print(f"== w{n}  (NFFT {sh['NFFT']}, SF {sh['SF']}, SM {sh['SM']}, SI {sh['SI']}, HS {sh['HS']})")
    print(f"   kernel vs exact      : {stats(kern - exact)}")
    print(f"   model  vs exact      : {stats(mdl - exact)}   identical to kernel {100*np.mean(mdl[nz] == kern[nz]):5.1f}%")
    if a.ablate:
        base = dict(radix=2, rnd="sym", pw_rnd="floor", tw="32768", internal="c32")
        variants = [("hardware emulation", {}, {}),
                    ("  forward FFT exact (float, one rounding)", {}, dict(fwd_float=True)),
                    ("  inverse FFT exact (float, one rounding)", {}, dict(inv_float=True)),
                    ("  both FFTs exact", {}, dict(fwd_float=True, inv_float=True)),
                    ("  twiddles exact (30-bit), stage rounding kept", dict(tw="exact"), {}),
                    ("  pointwise rounds half up instead of floor", dict(pw_rnd="half_up"), {}),
                    ("  both FFTs exact + pointwise half up (= model)", dict(pw_rnd="half_up"), dict(fwd_float=True, inv_float=True))]
        for label, chg, flags in variants:
            c = dict(base, **chg)
            em = layer_path(cur, p, sh, c["radix"], c["rnd"], c["pw_rnd"], c["tw"], c["internal"], **flags)
            print(f"   {label:50s} vs exact: {stats(em - exact)}   identical to kernel {100*np.mean(em[nz] == kern[nz]):5.1f}%")
        print()
        cur = Q.maxpool(kern)
        continue
    res = []
    for radix, rnd, pw, tw, internal in grid:
        if sh["NFFT"] & (sh["NFFT"] - 1) or (radix == 4 and round(np.log(sh["NFFT"]) / np.log(4)) != np.log(sh["NFFT"]) / np.log(4)):
            continue
        em = layer_path(cur, p, sh, radix, rnd, pw, tw, internal)
        res.append((np.mean(em[nz] == kern[nz]), np.abs(em - kern).mean(), (radix, rnd, pw, tw, internal), em))
    res.sort(key=lambda r: (-r[0], r[1]))
    for same, mad, cfg, em in res[: a.top]:
        print(f"   radix {cfg[0]} {cfg[4]} rnd {cfg[1]:7s} pw {cfg[2]:7s} tw {cfg[3]}: identical {100*same:5.1f}%  "
              f"mean|em-kern| {mad:5.3f}   emul vs exact: {stats(em - exact)}")
    print()
    cur = Q.maxpool(kern)