"""Relate smol's global error (mean relative L2 error of the output vs. the original model) to PSNR loss.

Usage:
    uv run --group examples examples/nafnet/calibrate_limits.py

Uses every 4th calibration crop (160 crops, scenes 1-20) with its clean SIDD ground truth, not the test split.
Assumes the edit-induced output change d is uncorrelated with the model's own error (worst case for small d
is roughly this; correlated changes can be better or worse). For a per-sample relative error e,
||d||^2 = e^2 ||O||^2, so MSE_new = MSE + e^2 * mean(O^2), PSNR loss = 10 log10(MSE_new / MSE).
The study's limits (0.2% per finding, 0.45% combined) come from this table: 0.45% ≈ 0.1 dB.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import MODEL, make_session  # noqa: E402

noisy = np.load(HERE / "data" / "calibration" / "image.npy", mmap_mode="r")[::4]
gt = np.load(HERE / "data" / "calibration_gt.npy", mmap_mode="r")[::4]
s = make_session(MODEL)
O = np.concatenate([s.run(None, {"image": np.ascontiguousarray(noisy[i:i + 1])})[0] for i in range(len(noisy))])
mse = ((np.clip(O, 0, 1) - gt) ** 2).mean(axis=(1, 2, 3))
p2 = (O**2).mean(axis=(1, 2, 3))
print(f"PSNR {np.mean(10 * np.log10(1 / mse)):.3f}  residual rms {np.sqrt(((O - noisy) ** 2).mean()):.4f}  "
      f"output rms {np.sqrt(p2.mean()):.3f}")
for e in [0.0005, 0.001, 0.002, 0.003, 0.004, 0.005, 0.01, 0.03]:
    loss = np.mean(10 * np.log10(1 / mse)) - np.mean(10 * np.log10(1 / (mse + e**2 * p2)))
    print(f"global error {e * 100:.2f}% -> PSNR loss ~{loss:.3f} dB")
