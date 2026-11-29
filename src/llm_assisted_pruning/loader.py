"""Prepare the base model: fix shapes, constant-fold, normalize, fold scales/BatchNorm, verify."""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import onnx

from . import runtime
from .data import Calibration
from .graph import Graph, attr, normalize
from .regions import FLOAT_TYPES, linear_op

EQUAL_TOL = 1e-4
N_VERIFY = 4


class LoaderError(Exception):
    pass


def model_input_names(model: onnx.ModelProto) -> list[str]:
    inits = {t.name for t in model.graph.initializer}
    return [i.name for i in model.graph.input if i.name not in inits]


def float_output_names(model: onnx.ModelProto) -> list[str]:
    return [o.name for o in model.graph.output if o.type.tensor_type.elem_type in FLOAT_TYPES]


def fix_input_shapes(model: onnx.ModelProto, calib: Calibration) -> None:
    for inp in model.graph.input:
        if inp.name not in calib.arrays:
            continue
        want = calib.sample_shape(inp.name)
        dims = inp.type.tensor_type.shape.dim
        if len(dims) != len(want):
            raise LoaderError(
                f"input '{inp.name}' has rank {len(dims)}, calibration samples have shape {want} (rank {len(want)})"
            )
        for d, w in zip(dims, want):
            if d.HasField("dim_value") and d.dim_value not in (w, 0):
                raise LoaderError(f"input '{inp.name}': model dimension {d.dim_value} != calibration {w} (shape {want})")
            d.ClearField("dim_param")
            d.dim_value = w


@contextmanager
def silence_fds():
    """Silence C/C++ level stdout/stderr (onnxsim prints warnings from native code)."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in saved + [devnull]:
            os.close(fd)


def simplify(model: onnx.ModelProto) -> tuple[onnx.ModelProto, str]:
    """Constant folding only (no op fusion), so the original structure and node names survive."""
    try:
        from onnxsim import simplify as onnxsim_simplify

        with silence_fds():
            simplified, ok = onnxsim_simplify(model, check_n=0, perform_optimization=False, tensor_size_threshold="1MB")
        if ok:
            return simplified, "onnxsim (constant folding)"
    except Exception:  # noqa: BLE001 - fall back to plain shape inference
        pass
    return model, "none (onnxsim failed)"


def _outputs_close(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    worst = 0.0
    for x, y in zip(a, b):
        x = x.astype(np.float64)
        y = y.astype(np.float64)
        denom = max(float(np.abs(x).max()), 1e-6)
        worst = max(worst, float(np.abs(x - y).max()) / denom)
    return worst


def verify_same(reference_session, graph: Graph, calib: Calibration, indices: list[int], names: list[str], what: str) -> float:
    sess = runtime.make_session(graph.model)
    worst = 0.0
    for i in indices:
        a = reference_session.run(names, calib.sample(i))
        b = sess.run(names, calib.sample(i))
        worst = max(worst, _outputs_close(a, b))
    if worst > EQUAL_TOL:
        raise LoaderError(f"{what} changed the model outputs (max relative difference {worst:.2e})")
    return worst


# ------------------------------------------------------------------- folding
def _channel_vector(c: np.ndarray, n_out: int, channel_axis: int, out_rank: int) -> np.ndarray | None:
    if c.size == 1:
        return np.full(n_out, float(c.reshape(-1)[0]), dtype=np.float64)
    if c.size != n_out:
        return None
    shape = (1,) * (out_rank - c.ndim) + tuple(c.shape)
    ax = channel_axis % out_rank
    if shape[ax] != n_out:
        return None
    return c.reshape(-1).astype(np.float64)


def _scale_linear(g: Graph, lo, s: np.ndarray, shift: np.ndarray | None = None) -> None:
    """Scale output channels of a linear op by s and add shift (in output units after scaling)."""
    node = g.node_by_name[lo.node]
    w = g.const(lo.weight).astype(np.float64)
    if lo.kind == "matmul":
        w = w * s[None, :]
    elif lo.kind == "gemm":
        w = w * (s[:, None] if attr(node, "transB", 0) else s[None, :])
    else:
        w = w * s[:, None, None, None]
    g.private_init(node, 1, w.astype(np.float32))
    if lo.bias is not None:
        b = g.const(lo.bias).astype(np.float64).reshape(-1)
        if b.size == 1:
            b = np.full(lo.out_features, b[0])
        b = b * s + (shift if shift is not None else 0.0)
        bias_holder = g.node_by_name[lo.bias_node] if lo.bias_node else node
        idx = list(bias_holder.input).index(lo.bias)
        shape = tuple(g.inits[lo.bias].dims)
        g.private_init(bias_holder, idx, b.reshape(shape if int(np.prod(shape)) == b.size else (-1,)).astype(np.float32))
    elif shift is not None and np.any(shift != 0):
        if lo.kind == "conv":
            name = g.add_init(shift.astype(np.float32), lo.weight + "_bias")
            while len(node.input) < 3:
                node.input.append("")
            node.input[2] = name
        elif lo.kind == "gemm":
            name = g.add_init(shift.astype(np.float32), lo.weight + "_bias")
            while len(node.input) < 3:
                node.input.append("")
            node.input[2] = name
        else:
            raise LoaderError("cannot add a bias to a MatMul without bias Add")


def _take_over_output(g: Graph, lo, folded_node) -> None:
    """Remove `folded_node` and let the linear op produce its output tensor directly."""
    producer = g.node_by_name[lo.bias_node] if lo.bias_node else g.node_by_name[lo.node]
    producer.output[0] = folded_node.output[0]
    g.remove_nodes({folded_node.name})


def fold_scales_and_bn(g: Graph) -> int:
    """Fold constant per-channel Mul and BatchNormalization into the preceding linear op. Returns the count."""
    folded = 0
    changed = True
    while changed:
        changed = False
        for node in list(g.model.graph.node):
            lo = linear_op(g, node)
            if lo is None:
                continue
            out = lo.output
            cons = g.consumers.get(out, [])
            if len(cons) != 1 or out in g.graph_outputs:
                continue
            nxt = cons[0]
            shape = g.shape(out)
            rank = len(shape) if shape else (4 if lo.kind == "conv" else 2)
            if nxt.op_type == "Mul":
                other = nxt.input[1] if nxt.input[0] == out else nxt.input[0]
                c = g.const(other)
                if c is None or c.dtype.kind != "f":
                    continue
                s = _channel_vector(c, lo.out_features, lo.channel_axis, rank)
                if s is None:
                    continue
                _scale_linear(g, lo, s)
                _take_over_output(g, lo, nxt)
                folded += 1
                changed = True
                break
            if nxt.op_type == "BatchNormalization" and lo.kind == "conv" and len([o for o in nxt.output if o]) == 1:
                scale, bias, mean, var = (g.const(t) for t in nxt.input[1:5])
                if any(v is None for v in (scale, bias, mean, var)):
                    continue
                eps = attr(nxt, "epsilon", 1e-5)
                s = scale.astype(np.float64) / np.sqrt(var.astype(np.float64) + eps)
                shift = bias.astype(np.float64) - mean.astype(np.float64) * s
                if lo.bias is None:
                    _scale_linear(g, lo, s, shift)
                else:
                    _scale_linear(g, lo, s, shift)
                _take_over_output(g, lo, nxt)
                folded += 1
                changed = True
                break
    return folded


# ------------------------------------------------------- large constants
LARGE_CONSTANT = 100_000  # elements


def restore_large_constants(g: Graph, original: onnx.ModelProto) -> int:
    """Constant folding can materialize huge tensors (e.g. expanded positional encodings) that the original
    model computes at runtime from small inputs. Put the original computation back for those, so the
    optimized model file does not grow. Returns the number of restored tensors."""
    orig = Graph(normalize(_copy(original)))
    orig_inits = set(orig.inits)
    big = [n for n, t in g.inits.items() if n not in orig_inits and int(np.prod(t.dims)) > LARGE_CONSTANT]
    if not big:
        return 0
    available = set(g.inits) - set(big) | set(g.producer) | set(g.graph_inputs)
    new_nodes: list[onnx.NodeProto] = []
    new_inits: dict[str, onnx.TensorProto] = {}
    added: set[str] = set()

    def need(t: str) -> bool:
        if not t or t in added:
            return True
        if t in available:
            return True
        if t in orig.inits:
            new_inits[t] = orig.inits[t]
            added.add(t)
            return True
        n = orig.producer.get(t)
        if n is None:
            return False
        if not all(need(i) for i in n.input):
            return False
        new_nodes.append(n)
        added.update(o for o in n.output if o)
        return True

    restored = 0
    for t in big:
        before_nodes, before_inits, before_added = len(new_nodes), dict(new_inits), set(added)
        if need(t):
            restored += 1
        else:  # cannot rebuild from the original graph: keep the folded tensor
            del new_nodes[before_nodes:]
            new_inits.clear()
            new_inits.update(before_inits)
            added.clear()
            added.update(before_added)
    if not restored:
        return 0
    restored_outputs = {o for n in new_nodes for o in n.output}
    keep_inits = [i for i in g.model.graph.initializer if i.name not in restored_outputs]
    del g.model.graph.initializer[:]
    g.model.graph.initializer.extend(keep_inits)
    g.model.graph.initializer.extend(new_inits.values())
    taken = {n.name for n in g.model.graph.node}
    for n in new_nodes:
        c = onnx.NodeProto()
        c.CopyFrom(n)
        while c.name in taken:
            c.name += "_restored"
        taken.add(c.name)
        g.model.graph.node.insert(0, c)
    _toposort(g.model)
    g.invalidate()
    return restored


def _copy(m: onnx.ModelProto) -> onnx.ModelProto:
    c = onnx.ModelProto()
    c.CopyFrom(m)
    return c


def _toposort(model: onnx.ModelProto) -> None:
    g = model.graph
    ready = {i.name for i in g.input} | {t.name for t in g.initializer} | {""}
    nodes = list(g.node)
    out: list[onnx.NodeProto] = []
    pending = nodes
    while pending:
        rest = []
        progressed = False
        for n in pending:
            if all(i in ready for i in n.input):
                out.append(n)
                ready.update(n.output)
                progressed = True
            else:
                rest.append(n)
        if not progressed:
            raise LoaderError("graph has a cycle or missing inputs after restoring constants")
        pending = rest
    del g.node[:]
    g.node.extend(out)


# ---------------------------------------------------------------------- main
def prepare_base_model(model_path: Path, calib: Calibration, quick: list[int]) -> tuple[Graph, dict]:
    """Return the base graph (fixed shapes, simplified, folded) and notes for the report."""
    original = onnx.load(str(model_path))
    names = model_input_names(original)
    missing = [n for n in names if n not in calib.arrays]
    if missing:
        raise LoaderError(f"no calibration data for model inputs {missing}")
    out_names = [o.name for o in original.graph.output]

    ref_session = runtime.make_session(model_path)
    fixed = onnx.ModelProto()
    fixed.CopyFrom(original)
    fix_input_shapes(fixed, calib)
    simplified, how = simplify(fixed)
    g = Graph(normalize(simplified))
    n_restored = restore_large_constants(g, fixed)
    g.infer()
    verify_idx = quick[:N_VERIFY]
    diff_simplify = verify_same(ref_session, g, calib, verify_idx, out_names, "simplification")
    n_folded = fold_scales_and_bn(g)
    g.eliminate_dead_nodes()
    g.infer()
    diff_fold = verify_same(ref_session, g, calib, verify_idx, out_names, "folding") if n_folded else diff_simplify
    onnx.checker.check_model(g.model, full_check=False)
    notes = {
        "simplification": how,
        "folded_ops": n_folded,
        "restored_constants": n_restored,
        "max_rel_diff": max(diff_simplify, diff_fold),
        "nodes_original": len(original.graph.node),
        "nodes_base": len(g.model.graph.node),
    }
    return g, notes
