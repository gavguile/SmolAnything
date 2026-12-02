"""Download the NAFNet-DeNoise ONNX export (SIDD real-noise denoising, width 64) from Qualcomm AI Hub.

Usage:
    uv run --group examples examples/nafnet/download_model.py [--out DIR]

Default output directory: models/ next to this script.

Result:
    <out>/nafnet_denoise-onnx-float/nafnet_denoise_onnx/nafnet_denoise.onnx   graph
    <out>/nafnet_denoise-onnx-float/nafnet_denoise_onnx/nafnet_denoise.data   external weights (~464 MB)
    <out>/nafnet_denoise-onnx-float/metadata.json

The release is pinned (Qualcomm AI Hub Models v0.68.0, linked from huggingface.co/qualcomm/NAFNet-DeNoise)
and checked by SHA-256, because the study's edits.json belongs to this exact model file.
NAFNet: Chen et al., "Simple Baselines for Image Restoration" (ECCV 2022), MIT license.
"""

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = ("https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/nafnet_denoise/"
       "releases/v0.68.0/nafnet_denoise-onnx-float.zip")
SHA256 = {
    "nafnet_denoise-onnx-float/nafnet_denoise_onnx/nafnet_denoise.onnx":
        "c2ecca2c0a5d935bfc671f4495235c6da8c286ad8890be6cc95641ec5969e760",
    "nafnet_denoise-onnx-float/nafnet_denoise_onnx/nafnet_denoise.data":
        "a41f74b64cef10d9f92f9d657c9b2afb3af759799e488ae91da5480df6193539",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "models")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / "nafnet_denoise-onnx-float.zip"
    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, archive)
    with zipfile.ZipFile(archive) as z:
        z.extractall(args.out)
    archive.unlink()

    for name, expected in SHA256.items():
        if sha256(args.out / name) != expected:
            raise SystemExit(f"checksum mismatch: {args.out / name} (the release changed?)")
    print(f"Downloaded NAFNet-DeNoise (Qualcomm AI Hub Models v0.68.0) to {args.out}")


if __name__ == "__main__":
    main()
