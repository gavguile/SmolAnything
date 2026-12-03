"""Latency of the DA3-Small ONNX models with ONNX Runtime on the GPU (CUDA, if available) and the CPU.

Usage (after `smol finalize` on the example study):
    uv run --group examples examples/depth_anything_v3/benchmark.py [name=model.onnx ...] [--gpu-runs N] [--cpu-runs N]

Default models: the original, the simplified fixed-shape graph without edits (study/.smol/base.onnx) and the
optimized model. Batch 1, 1x1x3x378x504, fp32, all graph optimizations, default threads.

The models run alternately, one round at a time (the order is reversed every other round), so that changes
of the machine's speed during the measurement (CPU clock, other programs) affect all of them alike. Reports
the median and the 10th/90th percentile per model, and the speedup over the first model as the median of
the per-round ratios. On the GPU, input and output stay on the device.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
DEFAULT = [f"original={HERE / 'models/onnx/model.onnx'}", f"simplified={HERE / 'study/.smol/base.onnx'}",
           f"optimized={HERE / 'study/optimized.onnx'}"]
INPUT, OUTPUT = "pixel_values", "predicted_depth"


def runner(path: str, provider: str, x: np.ndarray):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    s = ort.InferenceSession(path, so, providers=[provider])
    assert s.get_providers()[0] == provider, s.get_providers()
    if provider == "CUDAExecutionProvider":
        io = s.io_binding()
        io.bind_ortvalue_input(INPUT, ort.OrtValue.ortvalue_from_numpy(x, "cuda", 0))
        io.bind_output(OUTPUT, "cuda")
        return lambda: (s.run_with_iobinding(io), io.synchronize_outputs())
    return lambda: s.run([OUTPUT], {INPUT: x})


def bench(models: list[tuple[str, str]], provider: str, runs: int, x: np.ndarray) -> dict[str, np.ndarray]:
    fns = [(name, runner(path, provider, x)) for name, path in models]
    for _ in range(max(3, runs // 10)):
        for _, fn in fns:
            fn()
    ms = {name: [] for name, _ in fns}
    for r in range(runs):
        for name, fn in fns if r % 2 == 0 else fns[::-1]:
            t = time.perf_counter()
            fn()
            ms[name].append(1000 * (time.perf_counter() - t))
    return {k: np.array(v) for k, v in ms.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", default=DEFAULT)
    ap.add_argument("--gpu-runs", type=int, default=300)
    ap.add_argument("--cpu-runs", type=int, default=100)
    args = ap.parse_args()
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:  # noqa: BLE001 - no GPU libraries: CPU only
            pass
    ort.set_default_logger_severity(3)
    x = np.load(HERE / "data" / "test" / "pixel_values.npy", mmap_mode="r")[:1].copy()
    models = [tuple(m.split("=", 1)) for m in args.models]

    targets = [("CPUExecutionProvider", args.cpu_runs)]
    if "CUDAExecutionProvider" in ort.get_available_providers():
        targets.insert(0, ("CUDAExecutionProvider", args.gpu_runs))
    for provider, runs in targets:
        ms = bench(models, provider, runs, x)
        first = ms[models[0][0]]
        for name, v in ms.items():
            print(f"{provider[:-17]:5s} {name:10s} median {np.median(v):8.2f} ms  (p10 {np.percentile(v, 10):.2f}, "
                  f"p90 {np.percentile(v, 90):.2f}, {runs} runs)  speedup {np.median(first / v):.2f}x", flush=True)


if __name__ == "__main__":
    main()
