"""Download the DIODE depth validation set, an independent test set for the DA3-Small example.

Usage:
    uv run --group examples examples/depth_anything_v3/download_diode.py [--out DIR] [--delete-raw]

Default output directory: data/diode/ next to this script.

DIODE (Vasiljevic et al., 2019, MIT license, https://diode-dataset.org) is one of the monocular depth
benchmarks of the Depth Anything papers. Its validation set has 325 indoor and 446 outdoor RGB-D images
(1024x768, laser-scanned depth with validity masks) from scenes that have nothing to do with NYUv2,
so it tests the optimized model outside the indoor calibration data. 1024x768 has the same aspect ratio
as the model input (504x378), so no cropping is needed.

Downloads (resumable): val.tar.gz, 2.6 GB, checked against the MD5 published on the DIODE website.
Extracts to <out>/val/{indoors,outdoor}/scene_*/scan_*/*.png, *_depth.npy, *_depth_mask.npy.
"""

import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from download_nyu import download  # noqa: E402

URL = "http://diode-dataset.s3.amazonaws.com/val.tar.gz"
MD5 = "5c895d09201b88973c8fe4552a67dd85"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE / "data" / "diode")
    parser.add_argument("--delete-raw", action="store_true", help="delete val.tar.gz after extracting")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / "val.tar.gz"
    if not (args.out / "val").is_dir():
        download(URL, archive)
        md5 = hashlib.md5()
        with open(archive, "rb") as f:
            while chunk := f.read(1 << 24):
                md5.update(chunk)
        if md5.hexdigest() != MD5:
            raise SystemExit(f"{archive}: MD5 {md5.hexdigest()} does not match {MD5}; delete it and run again")
        print("extracting ...")
        with tarfile.open(archive) as tar:
            tar.extractall(args.out, filter="data")
    images = sorted((args.out / "val").rglob("*.png"))
    indoor = sum(1 for p in images if "indoors" in p.parts)
    print(f"{len(images)} images: {indoor} indoor, {len(images) - indoor} outdoor")
    if (indoor, len(images) - indoor) != (325, 446):
        raise SystemExit("unexpected image count: incomplete extraction?")
    if args.delete_raw and archive.exists():
        archive.unlink()
    print("done")


if __name__ == "__main__":
    main()
