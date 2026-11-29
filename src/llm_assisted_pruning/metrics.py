"""Global error against reference outputs; parameter and MAC counts."""

from __future__ import annotations

import numpy as np

from . import runtime
from .graph import Graph, attr
from .regions import FLOAT_TYPES


def per_sample_errors(graph: Graph, calib, indices: list[int], output_names: list[str], reference: dict[str, np.ndarray],
                      session=None) -> dict[str, np.ndarray]:
    """Relative L2 error per sample and output against reference[name][k] (k = position in indices)."""
    sess = session or runtime.make_session(graph.model)
    errs = {n: np.zeros(len(indices)) for n in output_names}
    for k, i in enumerate(indices):
        outs = sess.run(output_names, calib.sample(i))
        for n, y in zip(output_names, outs):
            ref = reference[n][k].astype(np.float64).reshape(-1)
            errs[n][k] = np.linalg.norm(y.astype(np.float64).reshape(-1) - ref) / max(np.linalg.norm(ref), 1e-12)
    return errs


def global_error(errs: dict[str, np.ndarray]) -> float:
    """Mean relative error over samples per output, max over outputs."""
    return max(float(v.mean()) for v in errs.values())


def compute_reference(graph: Graph, calib, indices: list[int], output_names: list[str]) -> dict[str, np.ndarray]:
    sess = runtime.make_session(graph.model)
    ref = {n: [] for n in output_names}
    for i in indices:
        for n, y in zip(output_names, sess.run(output_names, calib.sample(i))):
            ref[n].append(y[0] if y.shape[:1] == (1,) else y)
    return {n: np.stack(v) for n, v in ref.items()}


WEIGHT_SLOTS = {
    "MatMul": (0, 1), "Gemm": (0, 1, 2), "Conv": (1, 2), "ConvTranspose": (1, 2),
    "LayerNormalization": (1, 2), "BatchNormalization": (1, 2), "InstanceNormalization": (1, 2),
    "GroupNormalization": (1, 2), "PRelu": (1,), "Gather": (0,),
}
LINEAR_OPS = {"MatMul", "Gemm", "Conv", "ConvTranspose"}


def count_params(graph: Graph) -> int:
    """Learned parameters: float initializers in weight positions (linear/conv weights and biases,
    normalization scales, embeddings). Folded constants such as positional tables are not counted."""
    counted: set[str] = set()
    for n in graph.model.graph.node:
        slots = WEIGHT_SLOTS.get(n.op_type, ())
        for k in slots:
            if k < len(n.input) and n.input[k] in graph.inits:
                counted.add(n.input[k])
        if n.op_type == "Add":
            for k, t in enumerate(n.input):
                other = n.input[1 - k] if len(n.input) == 2 else ""
                p = graph.producer.get(other)
                if t in graph.inits and p is not None and p.op_type in LINEAR_OPS:
                    counted.add(t)
    return int(sum(int(np.prod(graph.inits[t].dims)) for t in counted if graph.inits[t].data_type in FLOAT_TYPES))


def count_macs(graph: Graph, sample: dict | None = None) -> int:
    """MACs of MatMul/Gemm/Conv ops. With a calibration sample, missing shapes are filled by one model run."""
    if sample is not None:
        graph.fill_runtime_shapes(sample)
    total = 0
    for n in graph.model.graph.node:
        if n.op_type == "MatMul":
            a, b = graph.shape(n.input[0]), graph.shape(n.input[1])
            o = graph.shape(n.output[0])
            if a and b and o:
                total += int(np.prod(o)) * a[-1]
        elif n.op_type == "Gemm":
            o = graph.shape(n.output[0])
            a = graph.shape(n.input[0])
            if a and o:
                k = a[0] if attr(n, "transA", 0) else a[-1]
                total += int(np.prod(o)) * k
        elif n.op_type in ("Conv", "ConvTranspose"):
            w = graph.shape(n.input[1])
            o = graph.shape(n.output[0])
            x = graph.shape(n.input[0])
            if w and o and x:
                if n.op_type == "Conv":
                    total += int(np.prod(o)) * int(np.prod(w[1:]))
                else:
                    total += int(np.prod(x)) * int(np.prod(w[1:]))
    return total
