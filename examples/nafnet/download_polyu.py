"""Download the PolyU real-world noisy image dataset, an independent test set for the NAFNet example.

Usage:
    uv run --group examples examples/nafnet/download_polyu.py [--out DIR]

PolyU (Xu, Li, Liang, Zhang and Zhang, "Real-world Noisy Image Denoising: A New Benchmark", 2018) has
100 crops of 512x512 from 40 scenes, taken with five DSLR/mirrorless cameras (Canon 5D Mark II, 80D, 600D,
Nikon D800, Sony A7 II) at ISO 800-12800. Ground truth is the mean of many shots of the static scene.
NAFNet was trained on SIDD (smartphones) and the study calibrated on SIDD as well, so PolyU tests other
cameras and another processing pipeline. Noisy images and ground truth are camera JPEGs.

License: non-commercial use only (teaching, research, personal experimentation), see License.txt in
https://github.com/csjunxu/PolyU-Real-World-Noisy-Images-Dataset. Downloaded from a pinned commit; every
file is checked against its git blob hash. No registration needed.

Writes to <out>/ (default: data/polyu/ next to this script):
    noisy.npy   (100, 3, 512, 512) uint8   RGB, *_real.JPG
    gt.npy      (100, 3, 512, 512) uint8   RGB, *_mean.JPG
    names.json  crop names in the same order
"""

import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = "csjunxu/PolyU-Real-World-Noisy-Images-Dataset"
COMMIT = "3af0f2646b267a00446fe4b7113a15e67bc80b4e"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url) as r:
        return r.read()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "data" / "polyu")
    args = parser.parse_args()

    tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1"))["tree"]
    blobs = {e["path"].removeprefix("CroppedImages/"): e["sha"] for e in tree if e["path"].startswith("CroppedImages/")}
    names = sorted(n.removesuffix("_real.JPG") for n in blobs if n.endswith("_real.JPG"))
    assert len(names) == 100 and all(f"{n}_mean.JPG" in blobs for n in names), len(names)

    args.out.mkdir(parents=True, exist_ok=True)
    arrays = {"noisy": np.zeros((100, 3, 512, 512), np.uint8), "gt": np.zeros((100, 3, 512, 512), np.uint8)}
    for i, name in enumerate(names):
        for key, suffix in (("noisy", "_real.JPG"), ("gt", "_mean.JPG")):
            data = fetch(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/CroppedImages/{name}{suffix}")
            if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != blobs[name + suffix]:
                raise SystemExit(f"{name}{suffix}: content does not match the pinned commit")
            img = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            assert img.shape == (512, 512, 3), (name, img.shape)
            arrays[key][i] = img.transpose(2, 0, 1)
        print(f"\r{i + 1}/100", end="", flush=True)
    print()
    for key, a in arrays.items():
        np.save(args.out / f"{key}.npy", a)
    (args.out / "names.json").write_text(json.dumps(names, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out}/noisy.npy, gt.npy, names.json")


if __name__ == "__main__":
    main()
