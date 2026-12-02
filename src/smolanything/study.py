"""Study directory: configuration, cache directory and file hashes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

CONFIG = "study.json"
CONTEXT = "context.md"
REPORT = "report.md"
EDITS = "edits.json"
CACHE = ".smol"

KNOWN_KEYS = {"model", "calibration", "outputs", "evaluate", "prune_unevaluated_outputs", "limits"}
# Default acceptance limits (global error), calibrated on the DA3 example
# (examples/depth_anything_v3/calibrate_limits.py). Studies can override them with
# "limits": {"finding": …, "combined": …} in study.json, e.g. after calibrating against their own task metric.
DEFAULT_FINDING_LIMIT = 0.01
DEFAULT_COMBINED_LIMIT = 0.03

CONTEXT_TEMPLATE = """# Model context

Describe the model for the LLM that optimizes it. Keep it short.

## Task

What does the model do?

## Inputs

What do the inputs mean, and how is the calibration data preprocessed?

## Outputs

What do the outputs mean? Which ones matter, and what does "accurate" mean for them?

## Architecture

Known facts about the architecture (backbone, heads, special parts).
"""


class StudyError(Exception):
    """A problem with the study configuration or its files."""


@dataclass
class Study:
    root: Path
    model_path: Path
    calibration_dir: Path
    outputs: list[str] | None
    evaluate_cmd: str | None
    prune_unevaluated_outputs: bool = False
    finding_limit: float = 0.01
    combined_limit: float = 0.03

    @property
    def cache_dir(self) -> Path:
        d = self.root / CACHE
        d.mkdir(exist_ok=True)
        return d

    @property
    def report_path(self) -> Path:
        return self.root / REPORT

    @property
    def edits_path(self) -> Path:
        return self.root / EDITS

    @classmethod
    def load(cls, root: str | Path) -> Study:
        root = Path(root).resolve()
        cfg_path = root / CONFIG
        if not cfg_path.is_file():
            raise StudyError(f"{cfg_path} not found. Create a study with `smol init`.")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        unknown = set(cfg) - KNOWN_KEYS
        if unknown:
            raise StudyError(f"unknown keys in {CONFIG}: {sorted(unknown)}")
        for key in ("model", "calibration"):
            if key not in cfg:
                raise StudyError(f"{CONFIG} needs a '{key}' entry")
        model = (root / cfg["model"]).resolve()
        calib = (root / cfg["calibration"]).resolve()
        if not model.is_file():
            raise StudyError(f"model not found: {model}")
        if not calib.is_dir():
            raise StudyError(f"calibration directory not found: {calib}")
        outputs = cfg.get("outputs")
        if outputs is not None and (not isinstance(outputs, list) or not all(isinstance(o, str) for o in outputs)):
            raise StudyError("'outputs' must be a list of output names")
        prune = cfg.get("prune_unevaluated_outputs", False)
        if not isinstance(prune, bool):
            raise StudyError("'prune_unevaluated_outputs' must be true or false")
        limits = cfg.get("limits", {})
        if not isinstance(limits, dict) or set(limits) - {"finding", "combined"}:
            raise StudyError("'limits' must be an object with optional keys 'finding' and 'combined'")
        finding = float(limits.get("finding", DEFAULT_FINDING_LIMIT))
        combined = float(limits.get("combined", DEFAULT_COMBINED_LIMIT))
        if not (0 < finding <= combined):
            raise StudyError("limits must satisfy 0 < finding ≤ combined")
        return cls(root, model, calib, outputs, cfg.get("evaluate"), prune, finding, combined)

    @classmethod
    def init(cls, root: str | Path, model: str | Path, calibration: str | Path) -> Study:
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        cfg_path = root / CONFIG
        if cfg_path.exists():
            raise StudyError(f"{cfg_path} already exists")

        def rel(p: str | Path) -> str:
            p = Path(p).resolve()
            try:
                return str(p.relative_to(root))
            except ValueError:
                import os

                return os.path.relpath(p, root)

        cfg = {"model": rel(model), "calibration": rel(calibration)}
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
        if not (root / CONTEXT).exists():
            (root / CONTEXT).write_text(CONTEXT_TEMPLATE, encoding="utf-8", newline="\n")
        if not (root / EDITS).exists():
            (root / EDITS).write_text(json.dumps({"version": 1, "edits": []}, indent=2) + "\n", encoding="utf-8", newline="\n")
        gi = root / ".gitignore"
        if not gi.exists():
            gi.write_text(".smol/\n*.onnx\n*.onnx.data\n", encoding="utf-8", newline="\n")
        return cls.load(root)


def file_hash(path: Path, cache_file: Path | None = None) -> str:
    """SHA-256 of a file (plus its external data file for ONNX models), cached by size and mtime."""
    path = Path(path).resolve()
    files = [path]
    if path.suffix == ".onnx":
        files += sorted(p for p in path.parent.glob(path.name + "_data*")) + sorted(path.parent.glob(path.name + ".data"))
    key = "|".join(f"{f}:{f.stat().st_size}:{f.stat().st_mtime_ns}" for f in files)
    cache = {}
    if cache_file is not None and cache_file.exists():
        cache = json.loads(cache_file.read_text(encoding="utf-8"))
        if key in cache:
            return cache[key]
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh:
            while chunk := fh.read(1 << 24):
                h.update(chunk)
    digest = h.hexdigest()
    if cache_file is not None:
        cache[key] = digest
        cache_file.write_text(json.dumps(cache, indent=1), encoding="utf-8", newline="\n")
    return digest


def dir_hash(directory: Path, names: list[str], cache_file: Path | None = None) -> str:
    h = hashlib.sha256()
    for n in sorted(names):
        h.update(n.encode())
        h.update(file_hash(directory / f"{n}.npy", cache_file).encode())
    return h.hexdigest()
