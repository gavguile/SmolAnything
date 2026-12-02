"""Example figure: noisy input, original NAFNet, optimized NAFNet, clean ground truth, and their difference.

Usage (after `smol finalize` on the example study):
    uv run --group examples examples/nafnet/make_figure.py [--out figures/comparison.jpg] [--crop N]

Without --crop, the crop is chosen by rule (not by eye): among the 10% most detailed test crops (gradient
energy of the clean image), the one whose PSNR change original -> optimized is closest to the median change.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from evaluate import MODEL, make_session  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--original", type=Path, default=MODEL)
ap.add_argument("--optimized", type=Path, default=HERE / "study" / "optimized.onnx")
ap.add_argument("--crop", type=int)
ap.add_argument("--out", type=Path, default=HERE / "figures" / "comparison.jpg")
a = ap.parse_args()

noisy = np.load(HERE / "data" / "test" / "noisy.npy", mmap_mode="r")
gt = np.load(HERE / "data" / "test" / "gt.npy", mmap_mode="r")
s0, s1 = make_session(a.original), make_session(a.optimized)


def run(s, i):
    out = s.run(None, {"image": np.ascontiguousarray(noisy[i:i + 1])})[0][0]
    return np.round(np.clip(out, 0, 1) * 255)


def psnr(o, g):
    return 10 * np.log10(255**2 / np.mean((o - np.round(g * 255)) ** 2))


if a.crop is None:
    n = len(noisy)
    detail = np.array([np.mean(np.abs(np.diff(gt[i], axis=1))) + np.mean(np.abs(np.diff(gt[i], axis=2))) for i in range(n)])
    delta = np.array([psnr(run(s1, i), gt[i]) - psnr(run(s0, i), gt[i]) for i in range(n)])
    detailed = np.argsort(-detail)[: n // 10]
    a.crop = int(detailed[np.argmin(np.abs(delta[detailed] - np.median(delta)))])
    print(f"median PSNR change {np.median(delta):+.3f} dB; chose crop {a.crop} "
          f"(change {delta[a.crop]:+.3f} dB)")

i = a.crop
o0, o1, g = run(s0, i), run(s1, i), gt[i]
img = lambda x: (x.transpose(1, 2, 0) / 255).clip(0, 1)  # noqa: E731
diff = np.abs(o1 - o0).mean(axis=0)
panels = [(img(np.round(noisy[i] * 255)), f"Noisy input ({psnr(np.round(noisy[i] * 255), gt[i]):.2f} dB)"),
          (img(o0), f"Original, 116M params ({psnr(o0, g):.2f} dB)"),
          (img(o1), f"Optimized, 97.5M params ({psnr(o1, g):.2f} dB)"),
          (img(np.round(g * 255)), "Clean ground truth"),
          (diff, "|Optimized − original| (0–4 levels)")]
fig, axes = plt.subplots(1, 5, figsize=(20, 4.6), constrained_layout=True)
for ax, (x, title) in zip(axes, panels):
    if x.ndim == 2:
        im = ax.imshow(x, cmap="magma", vmin=0, vmax=4)
        fig.colorbar(im, ax=ax, fraction=0.046, label="8-bit levels")
    else:
        ax.imshow(x, interpolation="nearest")
    ax.set_title(title, fontsize=11)
    ax.axis("off")
print(f"crop {i}: mean |difference| {diff.mean():.3f} levels, {np.mean(diff > 0) * 100:.1f}% of pixels differ")
a.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=64, pil_kwargs={"quality": 90})
print(f"wrote {a.out}")
