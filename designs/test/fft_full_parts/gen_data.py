#!/usr/bin/env python3
"""Inputs, RTPs and exact expected outputs for the fft_full_parts unit test (see Makefile)."""
import os
import numpy as np

rng = np.random.default_rng(7)
os.makedirs("data", exist_ok=True)
ITER, NFFT, OG, IN, SM = 4, 64, 2, 3, 12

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

# ---- cascade chain: 3 input channels, 2 outputs, 64 bins; |X|,|H| <= 9000 and SM = 12 make
# some outputs exceed int16, so the saturation behaviour shows
X = cplx((ITER, IN, NFFT), 9000); H = cplx((IN, OG, NFFT), 9000)
for c in range(IN):
    plio(f"data/x{c}.txt", inter(X[:, c, :]))
    np.savetxt(f"data/h{c}.txt", inter(H[c]), fmt="%d")
acc = np.einsum("icf,cof->iof", X.astype(np.complex128), H.astype(np.complex128))
re = srs_sym(np.real(acc).astype(np.int64), SM); im = srs_sym(np.imag(acc).astype(np.int64), SM)
plio("data/gold_chain.txt", inter(re + 1j * im))
plio("data/gold_chain_h0.txt", inter((re + 1j * im)[:, :OG // 2, :]))     # fft_pw_cascade_last2, out[0]
plio("data/gold_chain_h1.txt", inter((re + 1j * im)[:, OG // 2:, :]))     # out[1]
print(f"chain: {np.mean((np.abs(np.real(acc)) >= 32767.5 * 2**SM) | (np.abs(np.imag(acc)) >= 32767.5 * 2**SM)):.1%} of outputs saturate")

# ---- inverse FFT, 4 blocks of 1,024 per firing (no expected file: x86 against aiesim)
plio("data/xf.txt", inter(cplx((ITER, 4 * 1024), 2000)))

# ---- frontend, one channel (CH_OFF = 1 of 2), 128 samples, K = 7, NFFT = 256, chunks of 64
NS, K, NF, CHK = 128, 7, 256, 64
xs = rng.integers(-3000, 3001, (ITER, 2, NS))
stream = []
for i in range(ITER):
    for q in range(NS // CHK):
        for c in range(2):
            stream += list(xs[i, c, q * CHK:(q + 1) * CHK])
plio("data/fin.txt", stream)
blk = np.zeros((ITER, NF), dtype=np.complex128); blk[:, (K - 1) // 2:(K - 1) // 2 + NS] = xs[:, 1, :]
plio("data/gold_front.txt", inter(blk))

# ---- save kernel, 4 output channels, one block of 256, 128 samples, one chunk
vb = cplx((ITER, 4, NF), 3000); b = rng.integers(-500, 501, 4)
plio("data/vin.txt", inter(vb))
np.savetxt("data/bv.txt", b, fmt="%d")
out = np.maximum(np.real(vb[:, :, K - 1:K - 1 + NS]).astype(np.int64) + b[None, :, None], 0)
plio("data/gold_save.txt", out.ravel())
print("wrote data/")
