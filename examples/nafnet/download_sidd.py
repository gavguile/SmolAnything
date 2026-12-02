"""Download the SIDD validation crops and convert them to .npy files for the NAFNet example.

Usage:
    uv run --group examples examples/nafnet/download_sidd.py [--out DIR]

Default output directory: data/ next to this script.

Downloads (~315 MB, from a Hugging Face mirror at a pinned commit): the 1280 sRGB validation crops of SIDD
(Abdelhamed et al., CVPR 2018), 40 scenes x 32 crops of 256x256, noisy and clean, as LMDB.

Writes to <out>/:
    calibration/image.npy   (640, 3, 256, 256) float32   noisy crops, scenes 1-20: calibration data
    calibration_gt.npy      (640, 3, 256, 256) float32   clean crops, scenes 1-20: only for calibrate_limits.py
    test/noisy.npy          (640, 3, 256, 256) float32   noisy crops, scenes 21-40: model input
    test/gt.npy             (640, 3, 256, 256) float32   clean crops, scenes 21-40: ground truth

Values are 8-bit RGB / 255 without normalization, the model's input format. The split is by scene, so
calibration and test never show the same scene. calibration/ follows the generic calibration layout of
the tool: one <input_name>.npy per model input.
"""

import argparse
import io
from pathlib import Path

import lmdb
import numpy as np
from huggingface_hub import snapshot_download
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ID = "talib-sid/sidd-val"
REVISION = "b605bddcce95c3c537a58b51128bdcd00b583778"
SCENES, CROPS = 40, 32


def load(path: Path) -> np.ndarray:
    """All crops in scene order. Key ValidationBlocksSrgb_<i> holds scene i // 32 + 1, crop i % 32 + 1."""
    env = lmdb.open(str(path), readonly=True, lock=False)
    with env.begin() as txn:
        imgs = [np.asarray(Image.open(io.BytesIO(txn.get(f"ValidationBlocksSrgb_{i}".encode()))).convert("RGB"))
                for i in range(SCENES * CROPS)]
    env.close()
    return np.stack(imgs).transpose(0, 3, 1, 2).astype(np.float32) / 255.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "data")
    args = parser.parse_args()

    raw = Path(snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION,
                                 allow_patterns=["val/*_crops.lmdb/*"], local_dir=args.out / "sidd_raw"))
    noisy, gt = load(raw / "val" / "input_crops.lmdb"), load(raw / "val" / "gt_crops.lmdb")
    calib = np.arange(len(noisy)) < SCENES // 2 * CROPS   # scenes 1-20

    (args.out / "calibration").mkdir(parents=True, exist_ok=True)
    (args.out / "test").mkdir(parents=True, exist_ok=True)
    np.save(args.out / "calibration" / "image.npy", noisy[calib])
    np.save(args.out / "calibration_gt.npy", gt[calib])
    np.save(args.out / "test" / "noisy.npy", noisy[~calib])
    np.save(args.out / "test" / "gt.npy", gt[~calib])
    print(f"SIDD validation: calibration {calib.sum()} crops (scenes 1-20), test {(~calib).sum()} crops "
          f"(scenes 21-40) -> {args.out}")


if __name__ == "__main__":
    main()
