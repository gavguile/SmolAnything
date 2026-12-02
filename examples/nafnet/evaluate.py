"""PSNR / SSIM of a NAFNet denoising ONNX model (original or optimized) on the held-out SIDD test split.

Usage:
    uv run --group examples examples/nafnet/evaluate.py [--model PATH] [--data DIR]

Defaults: the downloaded original model and data/test/ next to this script.
Outputs are clipped to [0, 1] and rounded to 8 bit before scoring (as in NAFNet / SIDD).
The original model reaches PSNR 40.016 dB, SSIM 0.9182.
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "nafnet_denoise-onnx-float" / "nafnet_denoise_onnx" / "nafnet_denoise.onnx"


def make_session(model) -> ort.InferenceSession:
    """CUDA (ONNX Runtime defaults, as in the study) with CPU fallback."""
    if hasattr(ort, "preload_dlls"):  # CUDA/cuDNN libraries bundled with onnxruntime-gpu (not on macOS)
        try:
            ort.preload_dlls()
        except Exception:  # noqa: BLE001 - no GPU libraries: CPU
            pass
    providers = [p for p in ["CUDAExecutionProvider", "CPUExecutionProvider"] if p in ort.get_available_providers()]
    return ort.InferenceSession(str(model), providers=providers)


def ssim(a, b):
    # mean SSIM over channels, 11x11 gaussian window (sigma 1.5), data range 255
    from scipy.ndimage import gaussian_filter
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    f = lambda x: gaussian_filter(x, 1.5, truncate=3.5, axes=(-2, -1))  # noqa: E731
    mu_a, mu_b = f(a), f(b)
    sa, sb, sab = f(a * a) - mu_a**2, f(b * b) - mu_b**2, f(a * b) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + C1) * (2 * sab + C2)) / ((mu_a**2 + mu_b**2 + C1) * (sa + sb + C2))
    return m[..., 5:-5, 5:-5].mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--data", type=Path, default=HERE / "data" / "test")
    args = parser.parse_args()

    noisy = np.load(args.data / "noisy.npy", mmap_mode="r")
    gt = np.load(args.data / "gt.npy", mmap_mode="r")
    sess = make_session(args.model)
    iname, oname = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    psnr, ssims = [], []
    for i in range(len(noisy)):
        out = sess.run([oname], {iname: np.ascontiguousarray(noisy[i : i + 1])})[0][0]
        o = np.round(np.clip(out, 0, 1) * 255).astype(np.float64)
        g = np.round(gt[i] * 255).astype(np.float64)
        psnr.append(10 * np.log10(255**2 / np.mean((o - g) ** 2)))
        ssims.append(ssim(o, g))
    print(f"SIDD test split ({len(noisy)} crops, scenes 21-40): PSNR {np.mean(psnr):.3f} dB, SSIM {np.mean(ssims):.4f}")


if __name__ == "__main__":
    main()
