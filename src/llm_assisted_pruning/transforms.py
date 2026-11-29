"""The three replacements: remove a branch, reduce a pair's hidden width, low-rank a linear op.

Each replacement has a fit step (capture activations, compute new weights) and an apply step (edit the
graph with those weights). Replay can therefore reuse cached weights instead of refitting.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import onnx
from onnx import helper

from . import activations as act
from .fitting import gram, residual_stats, ridge_stats, select_channels_stats, stats
from .graph import Graph, attr, set_attr
from .regions import LinearOp, Region, linear_op

MAX_ROWS = 50_000
SELECTION = "lsq"  # "lsq": least-squares backward elimination; "importance": top-k by weight norm × RMS


class TransformError(Exception):
    pass


# ------------------------------------------------------------------- spec
@dataclass
class Spec:
    kind: str  # remove | width | rank
    k: int | None = None
    channels: list[int] | None = None

    @classmethod
    def parse(cls, text: str) -> Spec:
        text = text.strip()
        if text == "remove":
            return cls("remove")
        if text.startswith("width="):
            v = text[len("width="):]
            if v.startswith("@"):
                ch = json.loads(Path(v[1:]).read_text())
                if not isinstance(ch, list) or not all(isinstance(c, int) for c in ch):
                    raise TransformError("width=@file must contain a JSON list of channel indices")
                return cls("width", channels=sorted(set(ch)))
            return cls("width", k=int(v))
        if text.startswith("rank="):
            return cls("rank", k=int(text[len("rank="):]))
        raise TransformError(f"unknown replacement '{text}'. Use remove, width=<k>, width=@<file> or rank=<r>")

    def __str__(self) -> str:
        if self.kind == "remove":
            return "remove"
        if self.kind == "width":
            return f"width={self.k}" if self.channels is None else f"width=@{len(self.channels)} channels"
        return f"rank={self.k}"


LEVEL_FOR = {"remove": "branch", "width": "pair", "rank": "linear"}


@dataclass
class FitContext:
    calib: object
    indices: list[int]
    base: Graph
    max_rows: int = MAX_ROWS
    cache: dict = field(default_factory=dict)  # captured (X, Y) per region, reused across sizes

    def capture(self, cur: Graph, region: Region, lo: LinearOp, x_tensor: str, y_tensor: str):
        key = (region.id, x_tensor, y_tensor, id(cur))
        if key not in self.cache:
            self.cache[key] = act.capture_xy(cur, self.base, lo, x_tensor, y_tensor, self.calib, self.indices,
                                             self.max_rows, _seed(region))
        return self.cache[key]

    def stats(self, cur: Graph, region: Region, lo: LinearOp, x_tensor: str, y_tensor: str):
        """Regression statistics of the captured (X, Y), cached like the capture."""
        key = ("stats", region.id, x_tensor, y_tensor, id(cur))
        if key not in self.cache:
            X, Y = self.capture(cur, region, lo, x_tensor, y_tensor)
            self.cache[key] = stats(X, Y)
        return self.cache[key]


@dataclass
class Fitted:
    spec: str
    arrays: dict[str, np.ndarray] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


# ---------------------------------------------------------- weight access
def get_w(g: Graph, lo: LinearOp) -> np.ndarray:
    """Weight as a matrix [in_rows, out] in float64 (Conv: rows = Cin·kh·kw)."""
    w = g.const(lo.weight).astype(np.float64)
    node = g.node_by_name[lo.node]
    if lo.kind == "matmul":
        return w
    if lo.kind == "gemm":
        w = w.T if attr(node, "transB", 0) else w
        return w * float(attr(node, "alpha", 1.0))
    return w.reshape(w.shape[0], -1).T


def get_b(g: Graph, lo: LinearOp) -> np.ndarray:
    if lo.bias is None:
        return np.zeros(lo.out_features)
    b = g.const(lo.bias).astype(np.float64).reshape(-1)
    if lo.kind == "gemm":
        b = b * float(attr(g.node_by_name[lo.node], "beta", 1.0))
    if b.size == 1:
        b = np.full(lo.out_features, b[0])
    return b


def set_linear(g: Graph, lo: LinearOp, W: np.ndarray, b: np.ndarray, kernel: tuple[int, ...] | None = None) -> None:
    """Write weight matrix W [in_rows, out] and bias b [out] back in the op's native layout."""
    node = g.node_by_name[lo.node]
    out = W.shape[1]
    if lo.kind == "matmul":
        native = W
    elif lo.kind == "gemm":
        native = W.T if attr(node, "transB", 0) else W
        set_attr(node, "alpha", 1.0)
        set_attr(node, "beta", 1.0)
    else:
        kh, kw = kernel or lo.kernel
        native = W.T.reshape(out, -1, kh, kw)
    node.input[1] = g.add_init(native.astype(np.float32), lo.weight + "_lap")
    b32 = b.astype(np.float32).reshape(-1)
    if lo.kind in ("gemm", "conv"):
        name = g.add_init(b32, (lo.bias or lo.weight) + "_lap_b")
        while len(node.input) < 3:
            node.input.append("")
        node.input[2] = name
    elif lo.bias_node:
        add = g.node_by_name[lo.bias_node]
        idx = list(add.input).index(lo.bias)
        add.input[idx] = g.add_init(b32, lo.bias + "_lap")
    else:
        out_t = node.output[0]
        tmp = g.unique_name(out_t + "_lap_nobias")
        node.output[0] = tmp
        bname = g.add_init(b32, lo.weight + "_lap_b")
        add = helper.make_node("Add", [tmp, bname], [out_t], name=g.unique_name(lo.node + "/lap_bias"))
        pos = g.position[lo.node]
        nodes = list(g.model.graph.node)
        nodes.insert(pos + 1, add)
        del g.model.graph.node[:]
        g.model.graph.node.extend(nodes)
    g.invalidate()


def _linear(g: Graph, name: str) -> LinearOp:
    lo = linear_op(g, g.node_by_name[name])
    if lo is None:
        raise TransformError(f"{name} is no longer a linear op")
    return lo


def _seed(region: Region) -> int:
    return int(region.id[1:])


def _finalize(g: Graph) -> None:
    g.eliminate_dead_nodes()
    g.infer()
    onnx.checker.check_model(g.model, full_check=False)


# ------------------------------------------------------------------ remove
def fit_remove(cur: Graph, region: Region, ctx: FitContext) -> Fitted:
    return Fitted("remove", meta={})


def apply_remove(g: Graph, region: Region, fitted: Fitted) -> None:
    add = g.node_by_name[region.info["add"]]
    ident = helper.make_node("Identity", [region.info["skip"]], [add.output[0]], name=add.name)
    g.replace_node(add.name, [ident])
    _finalize(g)


# ------------------------------------------------------------------- width
def _channel_columns(channels: np.ndarray, kk: int) -> np.ndarray:
    return (channels[:, None] * kk + np.arange(kk)[None, :]).reshape(-1)


def fit_width(cur: Graph, region: Region, spec: Spec, ctx: FitContext) -> Fitted:
    a = _linear(cur, region.info["a"])
    b = _linear(cur, region.info["b"])
    hidden = a.out_features
    S = ctx.stats(cur, region, b, region.info["hidden_tensor"], b.output)
    kk = int(np.prod(b.kernel)) if b.kind == "conv" else 1
    Wb = get_w(cur, b)
    w_norm = np.linalg.norm(Wb.reshape(hidden, kk, -1), axis=(1, 2))
    mean_sq = (np.diag(S.G) / S.n + S.mx**2).reshape(hidden, kk).mean(axis=1)
    importance = w_norm * np.sqrt(np.clip(mean_sq, 0, None))
    if spec.channels is not None:
        keep = np.array(spec.channels, dtype=np.int64)
        if keep.min() < 0 or keep.max() >= hidden:
            raise TransformError(f"channel indices must be in [0, {hidden})")
    else:
        if not 1 <= spec.k < hidden:
            raise TransformError(f"width must be between 1 and {hidden - 1} (hidden width is {hidden})")
        if SELECTION == "lsq":
            keep = select_channels_stats(S, spec.k, group=kk)
        else:
            keep = np.sort(np.argsort(importance)[::-1][: spec.k])
    Sk = S.sub(_channel_columns(keep, kk))
    W, bias = ridge_stats(Sk)
    kept_share = float(importance[keep].sum() / max(importance.sum(), 1e-12))
    return Fitted(str(spec), arrays={"keep": keep, "W": W.astype(np.float32), "b": bias.astype(np.float32)},
                  meta={"local_error": residual_stats(Sk, W), "hidden": hidden, "kept": int(len(keep)),
                        "kept_importance": kept_share})


def _slice_const(g: Graph, node, idx: int, keep: np.ndarray, hidden: int, channel_axis: int, out_rank: int) -> None:
    arr = g.const(node.input[idx])
    if arr is None or arr.size <= 1 or arr.size != hidden:
        return
    axis = arr.ndim - 1 if channel_axis == -1 else arr.ndim - (out_rank - 1)
    if axis < 0 or arr.shape[axis] != hidden:
        raise TransformError(f"cannot slice per-channel constant {node.input[idx]}")
    node.input[idx] = g.add_init(np.take(arr, keep, axis=axis), node.input[idx] + "_lap")


def apply_width(g: Graph, region: Region, fitted: Fitted) -> None:
    a = _linear(g, region.info["a"])
    b = _linear(g, region.info["b"])
    keep = fitted.arrays["keep"].astype(np.int64)
    hidden = a.out_features
    out_rank = len(g.shape(a.output) or (0, 0, 0, 0))
    Wa = get_w(g, a)[:, keep]
    ba = get_b(g, a)[keep]
    set_linear(g, a, Wa, ba)
    for name in region.info["elementwise"]:
        node = g.node_by_name[name]
        for i in range(len(node.input)):
            if node.input[i] and g.is_const(node.input[i]):
                _slice_const(g, node, i, keep, hidden, a.channel_axis, out_rank)
    g.invalidate()
    b = _linear(g, region.info["b"])
    set_linear(g, b, fitted.arrays["W"].astype(np.float64), fitted.arrays["b"].astype(np.float64))
    _finalize(g)


# -------------------------------------------------------------------- rank
def _rank_ok(lo: LinearOp, r: int) -> None:
    kk = int(np.prod(lo.kernel)) if lo.kind == "conv" else 1
    rows = (lo.in_features // lo.group) * kk
    if lo.group != 1:
        raise TransformError("low-rank is not supported for grouped convolutions")
    if not 1 <= r < min(rows, lo.out_features):
        raise TransformError(f"rank must be between 1 and {min(rows, lo.out_features) - 1}")
    if r * (rows + lo.out_features) >= rows * lo.out_features:
        raise TransformError(f"rank {r} would not reduce parameters (break-even below {rows * lo.out_features // (rows + lo.out_features)})")


def fit_rank(cur: Graph, region: Region, spec: Spec, ctx: FitContext) -> Fitted:
    lo = _linear(cur, region.main_node)
    _rank_ok(lo, spec.k)
    S = ctx.stats(cur, region, lo, lo.input, lo.output)
    key = ("ygram", region.id, id(cur))
    if key not in ctx.cache:
        ctx.cache[key] = gram(ctx.capture(cur, region, lo, lo.input, lo.output)[1])
    Cyy, mu, _ = ctx.cache[key]
    vals, vecs = np.linalg.eigh(Cyy)
    U = vecs[:, np.argsort(vals)[::-1][: spec.k]]
    # Fit the first op to the projected target T = (Y - mean) U; its statistics follow from S.
    W1, b1 = ridge_stats(type(S)(S.n, S.mx, np.zeros(spec.k), S.G, S.R @ U, 0.0, 0.0))
    sse = S.syy - 2.0 * float(np.sum(W1 * (S.R @ U))) + float(np.sum(W1 * (S.G @ W1)))
    local = float(np.sqrt(max(sse, 0.0) / max(S.yy, 1e-24)))
    return Fitted(str(spec), arrays={"W1": W1.astype(np.float32), "b1": b1.astype(np.float32),
                                     "U": U.astype(np.float32), "mu": mu.astype(np.float32)},
                  meta={"local_error": local, "rank": spec.k})


def apply_rank(g: Graph, region: Region, fitted: Fitted) -> None:
    lo = _linear(g, region.main_node)
    node = g.node_by_name[lo.node]
    W1, b1, U, mu = (fitted.arrays[k] for k in ("W1", "b1", "U", "mu"))
    r = W1.shape[1]
    base = lo.node
    t1 = g.unique_name(base + "/lap_lowrank_1_out")
    if lo.kind == "conv":
        kh, kw = lo.kernel
        w1 = g.add_init(W1.T.reshape(r, -1, kh, kw).astype(np.float32), lo.weight + "_lap_r1")
        b1n = g.add_init(b1.astype(np.float32), lo.weight + "_lap_r1_b")
        w2 = g.add_init(U.reshape(U.shape[0], r, 1, 1).astype(np.float32), lo.weight + "_lap_r2")
        b2n = g.add_init(mu.astype(np.float32), lo.weight + "_lap_r2_b")
        keep_attrs = [a for a in node.attribute if a.name in ("pads", "strides", "dilations", "kernel_shape")]
        c1 = helper.make_node("Conv", [lo.input, w1, b1n], [t1], name=g.unique_name(base + "/lap_lowrank_1"))
        c1.attribute.extend(keep_attrs)
        c2 = helper.make_node("Conv", [t1, w2, b2n], [lo.output], name=g.unique_name(base + "/lap_lowrank_2"),
                              kernel_shape=[1, 1])
        new = [c1, c2]
    else:
        w1 = g.add_init(W1.astype(np.float32), lo.weight + "_lap_r1")
        b1n = g.add_init(b1.astype(np.float32), lo.weight + "_lap_r1_b")
        w2 = g.add_init(U.T.astype(np.float32), lo.weight + "_lap_r2")
        b2n = g.add_init(mu.astype(np.float32), lo.weight + "_lap_r2_b")
        t2 = g.unique_name(base + "/lap_lowrank_1b_out")
        t3 = g.unique_name(base + "/lap_lowrank_2_out")
        new = [
            helper.make_node("MatMul", [lo.input, w1], [t1], name=g.unique_name(base + "/lap_lowrank_1")),
            helper.make_node("Add", [t1, b1n], [t2], name=g.unique_name(base + "/lap_lowrank_1_bias")),
            helper.make_node("MatMul", [t2, w2], [t3], name=g.unique_name(base + "/lap_lowrank_2")),
            helper.make_node("Add", [t3, b2n], [lo.output], name=g.unique_name(base + "/lap_lowrank_2_bias")),
        ]
    if lo.bias_node:
        g.remove_nodes({lo.bias_node})
    g.replace_node(lo.node, new)
    _finalize(g)


# ---------------------------------------------------------------- dispatch
def check_level(region: Region, spec: Spec) -> None:
    need = LEVEL_FOR[spec.kind]
    if region.level != need:
        raise TransformError(f"'{spec.kind}' applies to {need} regions; {region.id} is a {region.level} region")


def fit(cur: Graph, region: Region, spec: Spec, ctx: FitContext) -> Fitted:
    check_level(region, spec)
    if spec.kind == "remove":
        return fit_remove(cur, region, ctx)
    if spec.kind == "width":
        return fit_width(cur, region, spec, ctx)
    return fit_rank(cur, region, spec, ctx)


def apply(g: Graph, region: Region, fitted: Fitted) -> None:
    kind = fitted.spec.split("=")[0]
    if kind == "remove":
        apply_remove(g, region, fitted)
    elif kind == "width":
        apply_width(g, region, fitted)
    else:
        apply_rank(g, region, fitted)
