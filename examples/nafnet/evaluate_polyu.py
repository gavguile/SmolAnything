"""PSNR / SSIM of a NAFNet denoising ONNX model (original or optimized) on the PolyU real-world noisy images.

Usage (after download_polyu.py):
    uv run --group examples examples/nafnet/evaluate_polyu.py [--model PATH] [--data DIR]

An independent test set: other cameras (DSLR/mirrorless instead of SIDD's smartphones) and other scenes,
never seen by the optimization or the choice of limits. The model has a fixed 256x256 input, so each
512x512 crop is denoised as 9 overlapping 256x256 tiles (stride 128) whose outputs are averaged; the
original and the optimized model are tiled the same way. Outputs are clipped and rounded to 8 bit and
scored against the 8-bit ground truth, as in evaluate.py.

On some dark, flat tiles the model breaks down and outputs unrelated colors and patterns. A tile counts as
broken if its output is more than twice as far (RMSE) from the ground truth as its noisy input. The script
reports all crops, the crops without a broken tile and the broken crops; compare models on the same crops.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import HERE, MODEL, make_session, ssim

TILE, STRIDE = 256, 128


def denoise(sess, img: np.ndarray) -> tuple[np.ndarray, list]:
    """img: 3xHxW float32 in [0, 1] -> (3xHxW output averaged over overlapping tiles, [(y, x, tile output)])."""
    iname, oname = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    _, h, w = img.shape
    out, count, tiles = np.zeros_like(img), np.zeros((1, h, w), np.float32), []
    for y in sorted({*range(0, h - TILE, STRIDE), h - TILE}):
        for x in sorted({*range(0, w - TILE, STRIDE), w - TILE}):
            t = sess.run([oname], {iname: np.ascontiguousarray(img[None, :, y : y + TILE, x : x + TILE])})[0][0]
            out[:, y : y + TILE, x : x + TILE] += t
            count[:, y : y + TILE, x : x + TILE] += 1
            tiles.append((y, x, t))
    return out / count, tiles


def to8(x: np.ndarray) -> np.ndarray:
    return np.round(np.clip(x, 0, 1) * 255).astype(np.float64)


def scores(out8: np.ndarray, gt8: np.ndarray) -> tuple[float, float]:
    return 10 * np.log10(255**2 / np.mean((out8 - gt8) ** 2)), ssim(out8, gt8)


def broken(tiles: list, img: np.ndarray, gt8: np.ndarray) -> bool:
    rmse = lambda a, b: np.sqrt(np.mean((a - b) ** 2))  # noqa: E731
    region = lambda a, y, x: a[:, y : y + TILE, x : x + TILE]  # noqa: E731
    return any(rmse(to8(t), region(gt8, y, x)) > 2 * rmse(to8(region(img, y, x)), region(gt8, y, x)) for y, x, t in tiles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "polyu")
    args = parser.parse_args()

    noisy = np.load(args.data / "noisy.npy").astype(np.float32) / 255
    gt = np.load(args.data / "gt.npy").astype(np.float64)
    names = json.loads((args.data / "names.json").read_text(encoding="utf-8"))
    sess = make_session(args.model)
    inp, out, bad = [], [], []
    for x, g in zip(noisy, gt):
        y, tiles = denoise(sess, x)
        inp.append(scores(to8(x), g))
        out.append(scores(to8(y), g))
        bad.append(broken(tiles, x, g))
    inp, out, bad = np.array(inp), np.array(out), np.array(bad)
    for label, sel in (("all", np.ones(len(bad), bool)), ("without broken tiles", ~bad), ("with broken tiles", bad)):
        if sel.any():
            print(f"PolyU, {sel.sum():3d} crops {label + ':':22s} noisy input PSNR {inp[sel, 0].mean():.3f} dB, "
                  f"SSIM {inp[sel, 1].mean():.4f} | denoised PSNR {out[sel, 0].mean():.3f} dB, SSIM {out[sel, 1].mean():.4f}")
    print("crops with broken tiles:", ", ".join(n for n, b in zip(names, bad) if b) or "none")


if __name__ == "__main__":
    main()
