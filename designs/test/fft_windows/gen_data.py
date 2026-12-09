#!/usr/bin/env python3
"""Inputs for the fft_windows unit test: one file per DSP Library FFT configuration."""
import os
import numpy as np
from configs import CONFIGS, ITER, unpack

rng = np.random.default_rng(11)
os.makedirs("data", exist_ok=True)
for name, n, frames, _inv, _shift, _c in map(unpack, CONFIGS):
    z = rng.integers(-2000, 2001, (ITER, frames * n, 2))
    np.savetxt(f"data/in_{name}.txt", z.reshape(-1, 4), fmt="%d")
print("wrote data/ for", len(CONFIGS), "configurations")
