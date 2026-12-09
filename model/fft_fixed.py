"""
fft_fixed.py -- the fixed-point transforms of the DSP Library FFT, in exact integer arithmetic.

The DSPLib FFT (fft_ifft_dit_1ch) works in stages: cint16 twiddles, cint32 data between
stages, a shift-and-round after every stage's twiddle products, and the TP_SHIFT plus
saturation in the last stage. fft_fixed emulates that for the details the documentation
leaves open; analysis/fft_emul.py searched them against the x86 simulation of the kernels,
and DSPLIB below is the configuration that matched (radix 2, cint32 between stages, rounding
half away from zero, twiddles 32768*w saturated). quant_eval.py --arith dsplib runs every
transform of the FFT path through it.
"""
import numpy as np

I16 = (-32768, 32767)

# The arithmetic of the library transforms, as analysis/fft_emul.py --ablate found it.
DSPLIB = dict(radix=2, rnd="sym", tw="32768", internal="c32")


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


def fft_fixed(xr, xi, inverse, shift, radix, rnd, tw, internal="c32", lim=I16[1]):
    """xr, xi int64 (..., N). DIT, natural-order in and out. Stage outputs are
    srs(a0*2^15 + sum of twiddle products, 15 + s_stage).
    internal 'c32': cint32 between stages, all of `shift` in the last stage, then saturation
    to +-lim (the documented DSPLib scheme; lim 32767 for cint16 data, 2^31-1 for cint32).
    'c16': the shift spread over the stages (1 bit per radix-2 stage, 2 per radix-4 stage, the
    rest in the last) with cint16 saturation after EVERY stage -- what a cint16-only data path
    would do."""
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
    return np.clip(xr, -lim - 1, lim), np.clip(xi, -lim - 1, lim)


def float_fft(xr, xi, inverse, shift):
    """ablation: exact transform, ONE rounding at the end (what quant_eval does by default)."""
    z = (np.fft.ifft(xr + 1j * xi, axis=-1) * xr.shape[-1]) if inverse else np.fft.fft(xr + 1j * xi, axis=-1)
    z = z / 2 ** shift
    return sat16(np.round(z.real).astype(np.int64)), sat16(np.round(z.imag).astype(np.int64))
