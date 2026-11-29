"""Download the Depth Anything 3 Small ONNX model from Hugging Face.

Usage:
    uv run scripts/download_model.py [--out models/da3-small] [--revision main]

Result:
    <out>/onnx/model.onnx        graph
    <out>/onnx/model.onnx_data   external weights (~105 MB)
    <out>/config.json
    <out>/source.json            repo id and the exact commit that was downloaded
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

REPO_ID = "onnx-community/depth-anything-v3-small"
FILES = ["onnx/model.onnx", "onnx/model.onnx_data", "config.json"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("models/da3-small"))
    parser.add_argument("--revision", default="main", help="branch, tag or commit hash")
    args = parser.parse_args()

    commit = HfApi().model_info(REPO_ID, revision=args.revision).sha
    snapshot_download(REPO_ID, revision=commit, allow_patterns=FILES, local_dir=args.out)

    for f in FILES:
        if not (args.out / f).is_file():
            raise SystemExit(f"missing after download: {args.out / f}")

    (args.out / "source.json").write_text(json.dumps({"repo_id": REPO_ID, "commit": commit}, indent=2) + "\n")
    print(f"Downloaded {REPO_ID}@{commit[:12]} to {args.out}")


if __name__ == "__main__":
    main()
