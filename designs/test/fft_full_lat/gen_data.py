#!/usr/bin/env python3
"""Inputs, RTPs and exact expected outputs for the fft_full_lat unit test (see Makefile)."""
import os
import numpy as np

rng = np.random.default_rng(11)
os.makedirs("data", exist_ok=True)
ITER, NFFT, OG, IN, SM = 4, 64, 4, 3, 12

def cplx(shape, m):
    return rng.integers(-m, m + 1, shape) + 1j * rng.integers(-m, m + 1, shape)

def inter(z):                                   # complex -> [re, im, re, im, ...] int
    a = np.empty(z.size * 2, dtype=np.int64)
    a[0::2] = np.real(z).ravel(); a[1::2] = np.imag(z).ravel()
    return a

def plio(path, ints):                           # 64-bit PLIO text: four int16 per line
    np.savetxt(path, np.asarray(ints, dtype=np.int64).reshape(-1, 4), fmt="%d")

def srs_sym(a, s):                              # round half away from zero, then saturate
    r = np.sign(a) * ((np.abs(a) + (1 << (s - 1))) >> s)
    return np.clip(r, -32768, 32767)

# ---- cascade chain ending in fft_pw_cascade_last4: 3 input channels, 4 outputs, 64 bins
X = cplx((ITER, IN, NFFT), 9000); H = cplx((IN, OG, NFFT), 9000)
for c in range(IN):
    plio(f"data/x{c}.txt", inter(X[:, c, :]))
    np.savetxt(f"data/h{c}.txt", inter(H[c]), fmt="%d")
acc = np.einsum("icf,cof->iof", X.astype(np.complex128), H.astype(np.complex128))
re = srs_sym(np.real(acc).astype(np.int64), SM); im = srs_sym(np.imag(acc).astype(np.int64), SM)
Y = re + 1j * im
for q, n in enumerate("abcd"):
    plio(f"data/gold_y4{n}.txt", inter(Y[:, q:q + 1, :]))     # out[q]: output channel q

# ---- w1 frontend, 1,024 I/Q samples interleaved, one full block of 2,048
NS, NF = 1024, 2048
xs = rng.integers(-32768, 32768, (ITER, NS, 2))
plio("data/fin.txt", xs.ravel())
def front(K, csel):
    s = (K - 1) // 2
    b = np.zeros((ITER, NF), dtype=np.complex128); b[:, s:s + NS] = xs[:, :, csel]
    return inter(b)
plio("data/gold_yv0.txt", front(7, 0)); plio("data/gold_yv1.txt", front(7, 1))
plio("data/gold_yv31.txt", front(31, 1)); plio("data/gold_ys1.txt", front(7, 1))

# ---- inverse FFT, 4 blocks of 256 per firing (no expected file: x86 against aiesim)
plio("data/xi.txt", inter(cplx((ITER, 4 * 256), 2000)))
print("wrote data/")
