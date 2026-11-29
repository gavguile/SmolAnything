import os
import sys
from pathlib import Path

os.environ["SMOL_DEVICE"] = "cpu"  # tests are CPU-only (CI has no GPU) and deterministic
sys.path.insert(0, str(Path(__file__).resolve().parent))
