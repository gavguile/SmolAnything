"""Download labeled NYUv2 and convert it to .npy files for the DA3-Small example.

Usage:
    uv run --group examples examples/depth_anything_v3/download_nyu.py [--out DIR] [--delete-raw]

Default output directory: data/ next to this script.

Downloads (resumable, ~3 GB):
    nyu_depth_v2_labeled.mat   1449 RGB-D images (640x480)
    splits.mat                 official train (795) / test (654) split

Writes to <out>/:
    calibration/pixel_values.npy  (795, 1, 3, 378, 504) float32   train split, calibration data
    test/pixel_values.npy         (654, 1, 3, 378, 504) float32   test split, model input
    test/depth.npy                (654, 480, 640)       float32   test split, ground-truth depth in metres
    meta.json                     sources, preprocessing and split indices

calibration/ follows the generic calibration layout of the tool: one <input_name>.npy per model input.

Preprocessing follows DA3's own input processor (upper_bound_resize, process_res=504):
resize the longest side to 504 with area interpolation, round each side to a multiple
of 14, scale to [0, 1], normalize with ImageNet mean/std. 640x480 -> 504x378.
The extra axis of size 1 is the "views" axis of the DA3 input.
"""

import argparse
import json
import urllib.request
from pathlib import Path

import h5py
import numpy as np
import scipy.io
from PIL import Image

HERE = Path(__file__).resolve().parent
BASE = "http://horatio.cs.nyu.edu/mit/silberman"
SOURCES = {
    "nyu_depth_v2_labeled.mat": f"{BASE}/nyu_depth_v2/nyu_depth_v2_labeled.mat",
    "splits.mat": f"{BASE}/indoor_seg_sup/splits.mat",
}

PROCESS_RES = 504
PATCH = 14
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def download(url: str, dest: Path) -> None:
    """Download url to dest, resuming a partial file. Skips if already complete."""
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
        total = int(r.headers["Content-Length"])
    have = dest.stat().st_size if dest.exists() else 0
    if have == total:
        print(f"{dest.name}: already downloaded")
        return
    if have > total:
        dest.unlink()
        have = 0

    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r, open(dest, "ab" if have else "wb") as f:
        if have and r.status != 206:  # server ignored the range: start over
            f.truncate(0)
            have = 0
        done, last = have, -1
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            pct = done * 100 // total
            if pct != last:
                print(f"\r{dest.name}: {pct:3d}% of {total / 1e9:.2f} GB", end="", flush=True)
                last = pct
    print()
    if dest.stat().st_size != total:
        raise SystemExit(f"{dest.name}: incomplete download, run the script again to resume")


def target_size(w: int, h: int) -> tuple[int, int]:
    """Same size computation as DA3's upper_bound_resize + make_divisible_by_resize."""
    scale = PROCESS_RES / max(w, h)
    w, h = round(w * scale), round(h * scale)
    return max(PATCH, round(w / PATCH) * PATCH), max(PATCH, round(h / PATCH) * PATCH)


def preprocess(rgb: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """HxWx3 uint8 -> 1x3xH'xW' float32 (views, channels, height, width)."""
    img = Image.fromarray(rgb).resize(size, Image.Resampling.BOX)  # area interpolation (downscaling)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "data")
    parser.add_argument("--delete-raw", action="store_true", help="delete the downloaded .mat files afterwards")
    args = parser.parse_args()

    raw = args.out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration").mkdir(exist_ok=True)
    (args.out / "test").mkdir(exist_ok=True)
    for name, url in SOURCES.items():
        download(url, raw / name)

    splits = scipy.io.loadmat(raw / "splits.mat")
    train = splits["trainNdxs"].ravel().astype(int) - 1  # MATLAB indices are 1-based
    test = splits["testNdxs"].ravel().astype(int) - 1
    assert len(train) == 795 and len(test) == 654, (len(train), len(test))

    with h5py.File(raw / "nyu_depth_v2_labeled.mat", "r") as mat:
        images = mat["images"]  # (1449, 3, 640, 480): N, C, W, H (MATLAB column-major)
        depths = mat["depths"]  # (1449, 640, 480): N, W, H, metres
        w, h = images.shape[2], images.shape[3]
        size = target_size(w, h)
        print(f"images {w}x{h} -> model input {size[0]}x{size[1]}")

        def write_inputs(name: str, idx: np.ndarray) -> None:
            out = np.lib.format.open_memmap(
                args.out / name, mode="w+", dtype=np.float32, shape=(len(idx), 1, 3, size[1], size[0])
            )
            for k, i in enumerate(idx):
                rgb = np.ascontiguousarray(images[i].transpose(2, 1, 0))  # -> H, W, C
                out[k] = preprocess(rgb, size)
            out.flush()
            print(f"wrote {name} {out.shape}")

        write_inputs("calibration/pixel_values.npy", train)
        write_inputs("test/pixel_values.npy", test)

        gt = np.lib.format.open_memmap(args.out / "test" / "depth.npy", mode="w+", dtype=np.float32, shape=(len(test), h, w))
        for k, i in enumerate(test):
            gt[k] = depths[i].T
        gt.flush()
        print(f"wrote test/depth.npy {gt.shape}")

    meta = {
        "sources": SOURCES,
        "preprocessing": {
            "process_res": PROCESS_RES,
            "method": "upper_bound_resize, area interpolation, round to multiple of 14",
            "input_size_wh": list(size),
            "mean": MEAN.tolist(),
            "std": STD.tolist(),
            "layout": "N, views, C, H, W",
        },
        "train_indices": train.tolist(),
        "test_indices": test.tolist(),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")

    if args.delete_raw:
        for name in SOURCES:
            (raw / name).unlink()
        raw.rmdir()
    print("done")


if __name__ == "__main__":
    main()
