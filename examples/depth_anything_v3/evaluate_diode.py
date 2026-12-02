"""Evaluate a DA3-Small ONNX model (original or optimized) on the DIODE validation set.

Usage (after download_diode.py):
    uv run --group examples examples/depth_anything_v3/evaluate_diode.py [--model PATH] [--data DIR]

An independent test set: neither the optimization nor the choice of limits ever saw DIODE, and it adds
outdoor scenes to the indoor-only NYUv2 data. Same protocol as evaluate.py, so the numbers are comparable:
    - preprocessing as for NYUv2 (DA3 input processor): 1024x768 -> 504x378
    - prediction resized to 1024x768 (bilinear), valid pixels from DIODE's depth mask (and depth > 1e-3 m)
    - median scale alignment per image
    - AbsRel = mean(|pred - gt| / gt), delta1 = fraction with max(pred/gt, gt/pred) < 1.25, averaged over images
The Depth Anything 3 paper aligns scale and shift (DA2 protocol) and reports no DA3-Small numbers, so
its DIODE results are not directly comparable to these.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from download_nyu import preprocess, target_size
from evaluate import HERE, MIN_DEPTH, make_session, score


def evaluate_diode(session, data: Path) -> dict[str, tuple[float, float, int]]:
    """Mean (AbsRel, delta1, images) for indoor, outdoor and all images."""
    images = sorted((data / "val").rglob("*.png"))
    results = {"indoor": [], "outdoor": []}
    for path in images:
        rgb = np.asarray(Image.open(path).convert("RGB"))
        h, w = rgb.shape[:2]
        x = preprocess(rgb, target_size(w, h))[None]
        depth = session.run(["predicted_depth"], {"pixel_values": x})[0][0, 0]
        depth = np.asarray(Image.fromarray(depth).resize((w, h), Image.Resampling.BILINEAR))
        gt = np.load(path.with_name(path.stem + "_depth.npy"))[..., 0]
        valid = (np.load(path.with_name(path.stem + "_depth_mask.npy")) > 0) & (gt > MIN_DEPTH)
        results["indoor" if "indoors" in path.parts else "outdoor"].append(score(depth[valid], gt[valid]))
    results["all"] = results["indoor"] + results["outdoor"]
    return {k: (*np.mean(v, axis=0).tolist(), len(v)) for k, v in results.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=HERE / "models" / "onnx" / "model.onnx")
    parser.add_argument("--data", type=Path, default=HERE / "data" / "diode")
    args = parser.parse_args()

    session = make_session(args.model)
    start = time.time()
    results = evaluate_diode(session, args.data)
    print(f"DIODE val, {session.get_providers()[0]}, {time.time() - start:.1f}s")
    for name, (abs_rel, delta1, n) in results.items():
        print(f"{name:8s} {n:4d} images  AbsRel {abs_rel:.5f}  delta1 {delta1:.5f}")


if __name__ == "__main__":
    main()
