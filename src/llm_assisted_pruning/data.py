"""Calibration data: one <input_name>.npy per model input, axis 0 = samples."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

SEED = 0
SEARCH_FRACTION = 0.8
QUICK_SIZE = 64


class DataError(Exception):
    pass


@dataclass
class Splits:
    search: list[int]
    heldout: list[int]
    quick: list[int]

    def get(self, name: str) -> list[int]:
        return {"search": self.search, "heldout": self.heldout, "quick": self.quick}[name]


class Calibration:
    def __init__(self, directory: Path, input_names: list[str]):
        self.directory = Path(directory)
        self.arrays: dict[str, np.ndarray] = {}
        for name in input_names:
            f = self.directory / f"{name}.npy"
            if not f.is_file():
                raise DataError(f"calibration file missing for model input '{name}': {f}")
            self.arrays[name] = np.load(f, mmap_mode="r")
        lengths = {len(a) for a in self.arrays.values()}
        if len(lengths) != 1:
            raise DataError(f"calibration arrays have different lengths along axis 0: {lengths}")
        self.n = lengths.pop()
        if self.n < 2:
            raise DataError("calibration data needs at least 2 samples")

    def sample(self, i: int) -> dict[str, np.ndarray]:
        return {k: np.ascontiguousarray(a[i : i + 1]) for k, a in self.arrays.items()}

    def sample_shape(self, name: str) -> tuple[int, ...]:
        """Shape of one sample as fed to the model (batch size 1)."""
        return (1,) + tuple(self.arrays[name].shape[1:])

    def splits(self) -> Splits:
        perm = np.random.default_rng(SEED).permutation(self.n)
        n_search = max(1, int(np.floor(SEARCH_FRACTION * self.n)))
        search = sorted(int(i) for i in perm[:n_search])
        heldout = sorted(int(i) for i in perm[n_search:])
        quick = sorted(int(i) for i in perm[: min(QUICK_SIZE, n_search)])
        return Splits(search, heldout, quick)
