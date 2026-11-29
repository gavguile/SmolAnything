"""Side-by-side depth maps of the original and the optimized DA3-Small on NYUv2 test images.

Usage (after `smol finalize` on the example study):
    uv run --group examples examples/depth_anything_v3/make_figure.py [--out figures/comparison.jpg]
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
from evaluate import make_session  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", type=Path, default=HERE / "models" / "onnx" / "model.onnx")
    ap.add_argument("--optimized", type=Path, default=HERE / "study" / "optimized.onnx")
    ap.add_argument("--images", type=int, nargs="+", default=[12, 270, 512])
    ap.add_argument("--out", type=Path, default=HERE / "figures" / "comparison.jpg")
    args = ap.parse_args()

    x = np.load(HERE / "data" / "test" / "pixel_values.npy", mmap_mode="r")
    orig, opt = make_session(args.original), make_session(args.optimized)
    rows = len(args.images)
    fig, axes = plt.subplots(rows, 4, figsize=(16, 3.1 * rows), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for r, i in enumerate(args.images):
        inp = {"pixel_values": np.ascontiguousarray(x[i:i + 1])}
        d0 = orig.run(["predicted_depth"], inp)[0][0, 0]
        d1 = opt.run(["predicted_depth"], inp)[0][0, 0]
        rgb = np.clip(x[i, 0].transpose(1, 2, 0) * STD + MEAN, 0, 1)
        lo, hi = np.percentile(d0, [2, 98])
        rel = np.abs(d1 - d0) / np.maximum(np.abs(d0), 1e-6)
        panels = [(rgb, None, "NYUv2 test image"), (d0, "Spectral_r", "Original DA3-Small (25.8M parameters)"),
                  (d1, "Spectral_r", "Optimized (18.5M parameters)"), (rel, "magma", "Relative difference (0–5%)")]
        for c, (img, cmap, title) in enumerate(panels):
            ax = axes[r, c]
            if cmap == "Spectral_r":
                im = ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi)
            elif cmap == "magma":
                im = ax.imshow(img, cmap=cmap, vmin=0, vmax=0.05)
                fig.colorbar(im, ax=ax, fraction=0.035, format=lambda v, _: f"{100 * v:.0f}%")
            else:
                ax.imshow(img)
            if r == 0:
                ax.set_title(title, fontsize=11)
            ax.axis("off")
        print(f"image {i}: mean relative difference {100 * rel.mean():.2f}%")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=80, pil_kwargs={"quality": 88})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
