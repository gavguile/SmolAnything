"""Latency of ONNX models with ONNX Runtime on the GPU (CUDA, if available) and the CPU. Batch 1, 1x3x256x256, fp32.

Usage:
    uv run --group examples examples/nafnet/benchmark.py name=model.onnx ... [--gpu-runs N] [--cpu-runs N]

Reports the median and the 10th/90th percentile per model. On the GPU, input and output stay on the device,
so the time is pure compute plus synchronization.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("models", nargs="+")
ap.add_argument("--gpu-runs", type=int, default=200)
ap.add_argument("--cpu-runs", type=int, default=30)
a = ap.parse_args()
x = np.load(HERE / "data" / "test" / "noisy.npy", mmap_mode="r")[:1].copy()
if hasattr(ort, "preload_dlls"):
    try:
        ort.preload_dlls()
    except Exception:  # noqa: BLE001 - no GPU libraries: CPU only
        pass


def bench(path, prov, runs):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(path, so, providers=prov)
    assert s.get_providers()[0] == prov[0], s.get_providers()
    feed = {s.get_inputs()[0].name: x}
    if prov[0] == "CUDAExecutionProvider":
        io = s.io_binding()
        io.bind_ortvalue_input(s.get_inputs()[0].name, ort.OrtValue.ortvalue_from_numpy(x, "cuda", 0))
        io.bind_output(s.get_outputs()[0].name, "cuda")
        run = lambda: (s.run_with_iobinding(io), io.synchronize_outputs())  # noqa: E731
    else:
        run = lambda: s.run(None, feed)  # noqa: E731
    for _ in range(max(5, runs // 10)):
        run()
    t = []
    for _ in range(runs):
        t0 = time.perf_counter()
        run()
        t.append((time.perf_counter() - t0) * 1000)
    return np.median(t), np.percentile(t, 10), np.percentile(t, 90)


targets = [("CPUExecutionProvider", a.cpu_runs)]
if "CUDAExecutionProvider" in ort.get_available_providers():
    targets.insert(0, ("CUDAExecutionProvider", a.gpu_runs))
for prov, runs in targets:
    for m in a.models:
        name, path = m.split("=", 1)
        med, p10, p90 = bench(path, [prov], runs)
        print(f"{prov[:-17]:5s} {name:10s} median {med:8.2f} ms  (p10 {p10:.2f}, p90 {p90:.2f}, {runs} runs)", flush=True)
