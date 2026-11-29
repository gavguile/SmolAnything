"""ONNX Runtime sessions: GPU (CUDA) when available, otherwise CPU."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

_preloaded = False
MAX_INLINE_BYTES = 1_800_000_000
SCRATCH: Path | None = None  # directory for models too large to pass to ONNX Runtime from memory


def _preload() -> None:
    global _preloaded
    if not _preloaded:
        ort.set_default_logger_severity(3)
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:  # noqa: BLE001 - CUDA libraries are optional
                pass
        _preloaded = True


def providers() -> list:
    """CUDA (with TF32 disabled, so results match the CPU to ~1e-6) when available, else CPU."""
    if os.environ.get("SMOL_DEVICE", "").lower() == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        return [("CUDAExecutionProvider", {"use_tf32": "0"}), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def make_session(model: onnx.ModelProto | str | Path, scratch: Path | None = None) -> ort.InferenceSession:
    """Create a session from a model in memory (or a path). Large models go through a scratch file."""
    _preload()
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if isinstance(model, (str, Path)):
        return ort.InferenceSession(str(model), opts, providers=providers())
    if model.ByteSize() < MAX_INLINE_BYTES:
        return ort.InferenceSession(model.SerializeToString(), opts, providers=providers())
    scratch = scratch or SCRATCH
    if scratch is None:
        raise ValueError("model too large to load from memory and no scratch directory given")
    path = scratch / "session_model.onnx"
    onnx.save(model, str(path), save_as_external_data=True, location=path.name + ".data")
    return ort.InferenceSession(str(path), opts, providers=providers())


def device_name(session: ort.InferenceSession) -> str:
    p = session.get_providers()[0]
    return "GPU (CUDA)" if p == "CUDAExecutionProvider" else "CPU"


def run(session: ort.InferenceSession, calibration, indices, output_names: list[str]) -> Iterator[list[np.ndarray]]:
    for i in indices:
        yield session.run(output_names, calibration.sample(i))


def with_outputs(model: onnx.ModelProto, tensor_names: list[str], value_infos: dict[str, onnx.ValueInfoProto]) -> onnx.ModelProto:
    """Copy of the model with extra graph outputs (types/shapes from shape inference)."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    existing = {o.name for o in m.graph.output}
    for t in tensor_names:
        if t in existing:
            continue
        if t in value_infos:
            m.graph.output.append(value_infos[t])
        else:
            m.graph.output.append(onnx.helper.make_empty_tensor_value_info(t))
        existing.add(t)
    return m
