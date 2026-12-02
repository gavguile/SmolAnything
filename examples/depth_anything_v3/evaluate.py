"""Evaluate a DA3-Small ONNX model (original or optimized) against NYUv2 ground-truth depth.

Usage:
    uv run --group examples examples/depth_anything_v3/evaluate.py [--model PATH] [--data DIR] [-n 0]

Defaults: the downloaded original model and data/ next to this script.
Run it on the original model first to confirm the example setup works.

Evaluation protocol:
    - prediction resized to 480x640 (bilinear)
    - Eigen crop [45:471, 41:601], valid depth in (1e-3, 10] m
    - median scale alignment per image
    - AbsRel = mean(|pred - gt| / gt), delta1 = fraction with max(pred/gt, gt/pred) < 1.25

If preprocessing is right, AbsRel should be clearly below 0.15 and delta1 clearly above 0.8.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
EIGEN_CROP = (slice(45, 471), slice(41, 601))
MIN_DEPTH, MAX_DEPTH = 1e-3, 10.0


def evaluate(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """pred: model-resolution depth, gt: 480x640 depth. Returns (AbsRel, delta1) for one image."""
    h, w = gt.shape
    pred = np.asarray(Image.fromarray(pred).resize((w, h), Image.Resampling.BILINEAR))
    pred, gt = pred[EIGEN_CROP], gt[EIGEN_CROP]
    valid = (gt > MIN_DEPTH) & (gt <= MAX_DEPTH)
    return score(pred[valid], gt[valid])


def score(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """pred, gt: valid pixels only. Median scale alignment, then (AbsRel, delta1)."""
    pred = pred * (np.median(gt) / np.median(pred))
    abs_rel = float(np.mean(np.abs(pred - gt) / gt))
    delta1 = float(np.mean(np.maximum(pred / gt, gt / pred) < 1.25))
    return abs_rel, delta1


def make_session(model) -> ort.InferenceSession:
    """model: path or serialized bytes. CUDA with TF32 disabled (exact), CPU fallback."""
    if hasattr(ort, "preload_dlls"):  # CUDA/cuDNN libraries bundled with onnxruntime-gpu (not on macOS)
        try:
            ort.preload_dlls()
        except Exception:  # noqa: BLE001 - no GPU libraries: CPU
            pass
    ort.set_default_logger_severity(3)
    options = ort.SessionOptions()
    options.log_severity_level = 3  # errors only
    providers = [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"]
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        providers = providers[1:]
    return ort.InferenceSession(model if isinstance(model, bytes) else str(model), options, providers=providers)


def evaluate_session(session: ort.InferenceSession, data: Path = HERE / "data", n: int = 0) -> tuple[float, float]:
    """Mean AbsRel and delta1 over the first n test images (0 = all)."""
    x = np.load(data / "test" / "pixel_values.npy", mmap_mode="r")
    gt = np.load(data / "test" / "depth.npy", mmap_mode="r")
    n = len(x) if n == 0 else min(n, len(x))
    scores = []
    for i in range(n):
        depth = session.run(["predicted_depth"], {"pixel_values": np.ascontiguousarray(x[i : i + 1])})[0]
        scores.append(evaluate(depth[0, 0], np.asarray(gt[i])))
    abs_rel, delta1 = np.mean(scores, axis=0)
    return float(abs_rel), float(delta1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=HERE / "models" / "onnx" / "model.onnx")
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("-n", type=int, default=0, help="number of test images (0 = all 654)")
    args = parser.parse_args()

    session = make_session(args.model)
    start = time.time()
    abs_rel, delta1 = evaluate_session(session, args.data, args.n)
    n = 654 if args.n == 0 else args.n
    print(f"NYUv2 test, {n} images, {session.get_providers()[0]}, {time.time() - start:.1f}s")
    print(f"AbsRel  {abs_rel:.5f}")
    print(f"delta1  {delta1:.5f}")
    if abs_rel > 0.15 or delta1 < 0.8:
        raise SystemExit("Results look wrong: check preprocessing and that predicted_depth is depth (not disparity).")


if __name__ == "__main__":
    main()
