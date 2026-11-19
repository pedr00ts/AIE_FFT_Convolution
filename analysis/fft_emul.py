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


# ------------------------------------------------------------------ integer helpers
def srs(v, s, mode):
    """shift right by s with rounding mode; v int64 array; s >= 0."""
    if s <= 0:
        return v << (-s) if s < 0 else v
    h = np.int64(1) << (s - 1)
    if mode == "floor":
        return v >> s
    if mode == "half_up":
        return (v + h) >> s
    if mode == "sym":
        return np.sign(v) * ((np.abs(v) + h) >> s)
    if mode == "even":
        q = v >> s; r = v - (q << s)
        up = (r > h) | ((r == h) & (q & 1 == 1))
        return q + up
    raise ValueError(mode)


def sat16(v):
    return np.clip(v, *I16)


def twiddles(N, inverse, tw):
    k = np.arange(N)
    w = np.exp((2j if inverse else -2j) * np.pi * k / N)
    if tw == "exact":                           # ablation: 30-bit twiddles, no saturation
        q = np.round(w * 2 ** 30)
        return q.real.astype(np.int64), q.imag.astype(np.int64)
    if tw == "32767":
        q = np.round(w * 32767)
    else:
        q = np.round(w * 32768)
    return np.clip(q.real, *I16).astype(np.int64), np.clip(q.imag, *I16).astype(np.int64)


def cmul(ar, ai, br, bi):
    return ar * br - ai * bi, ar * bi + ai * br


def digit_reverse(N, radix):
    nd = int(round(np.log(N) / np.log(radix)))
    idx = np.arange(N); rev = np.zeros(N, dtype=np.int64); t = idx.copy()
    for _ in range(nd):
        rev = rev * radix + t % radix; t //= radix
    return rev


def fft_fixed(xr, xi, inverse, shift, radix, rnd, tw, internal="c32"):
    """xr, xi int64 (..., N). DIT, natural-order in and out. Stage outputs are
    srs(a0*2^15 + sum of twiddle products, 15 + s_stage).
    internal 'c32': cint32 between stages, all of `shift` in the last stage, then cint16
    saturation (the documented DSPLib scheme). 'c16': the shift spread over the stages
    (1 bit per radix-2 stage, 2 per radix-4 stage, the rest in the last) with cint16
    saturation after EVERY stage -- what a cint16-only data path would do."""
    left = shift
    tb = 30 if tw == "exact" else 15
    N = xr.shape[-1]
    wr, wi = twiddles(N, inverse, tw)
    r = digit_reverse(N, radix)
    xr, xi = xr[..., r].copy(), xi[..., r].copy()
    nst = int(round(np.log(N) / np.log(radix)))
    span = 1
    for st in range(nst):
        last = st == nst - 1
        if internal == "c32":
            s_st = shift if last else 0
        else:
            s_st = left if last else min(left, 1 if radix == 2 else 2)
            left -= s_st
        sh = tb + s_st
        grp = span * radix
        yr, yi = np.empty_like(xr), np.empty_like(xi)
        for j in range(span):
            step = N // grp
            # inputs of every butterfly of this j: positions base + j + q*span
            bases = np.arange(0, N, grp)
            a_r, a_i = [], []
            for q in range(radix):
                pos = bases + j + q * span
                vr, vi = xr[..., pos], xi[..., pos]
                if q == 0:
                    a_r.append(vr << tb); a_i.append(vi << tb)
                else:
                    k = (j * q * step) % N
                    pr, pi = cmul(vr, vi, wr[k], wi[k])
                    a_r.append(pr); a_i.append(pi)
            for m in range(radix):
                sr = np.zeros_like(a_r[0]); si = np.zeros_like(a_i[0])
                for q in range(radix):
                    e = (m * q) % radix                    # multiply by w_radix^(m*q)
                    if radix == 2:
                        c = (1, 0) if e == 0 else (-1, 0)
                    else:
                        c = [(1, 0), (0, 1), (-1, 0), (0, -1)][e] if inverse else \
                            [(1, 0), (0, -1), (-1, 0), (0, 1)][e]
                    sr = sr + c[0] * a_r[q] - c[1] * a_i[q]
                    si = si + c[0] * a_i[q] + c[1] * a_r[q]
                pos = bases + j + m * span
                yr[..., pos] = srs(sr, sh, rnd); yi[..., pos] = srs(si, sh, rnd)
                if internal == "c16":
                    yr[..., pos] = sat16(yr[..., pos]); yi[..., pos] = sat16(yi[..., pos])
        xr, xi = yr, yi
        span = grp
    return sat16(xr), sat16(xi)


def float_fft(xr, xi, inverse, shift):
    """ablation: exact transform, ONE rounding at the end (what quant_eval does)."""
    z = (np.fft.ifft(xr + 1j * xi, axis=-1) * xr.shape[-1]) if inverse else np.fft.fft(xr + 1j * xi, axis=-1)
    z = z / 2 ** shift
    return sat16(np.round(z.real).astype(np.int64)), sat16(np.round(z.imag).astype(np.int64))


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