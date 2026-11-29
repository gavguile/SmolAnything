"""Capture activations as row matrices: one row per token (MatMul/Gemm) or spatial position (Conv)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from . import runtime
from .graph import Graph, attr
from .regions import LinearOp


@dataclass
class ConvGeom:
    kernel: tuple[int, int]
    strides: tuple[int, int]
    pads: tuple[int, int, int, int]  # top, left, bottom, right
    dilations: tuple[int, int]

    @classmethod
    def of(cls, g: Graph, lo: LinearOp) -> ConvGeom:
        node = g.node_by_name[lo.node]
        kh, kw = lo.kernel
        s = tuple(attr(node, "strides", [1, 1]))
        p = tuple(attr(node, "pads", [0, 0, 0, 0]))
        d = tuple(attr(node, "dilations", [1, 1]))
        return cls((kh, kw), (s[0], s[1]), (p[0], p[1], p[2], p[3]), (d[0], d[1]))

    def out_hw(self, h: int, w: int) -> tuple[int, int]:
        kh, kw = self.kernel
        eh = (kh - 1) * self.dilations[0] + 1
        ew = (kw - 1) * self.dilations[1] + 1
        ho = (h + self.pads[0] + self.pads[2] - eh) // self.strides[0] + 1
        wo = (w + self.pads[1] + self.pads[3] - ew) // self.strides[1] + 1
        return ho, wo

    @property
    def is_pointwise(self) -> bool:
        return self.kernel == (1, 1) and self.strides == (1, 1) and self.pads == (0, 0, 0, 0)


def unfold_at(x: np.ndarray, geom: ConvGeom, positions: np.ndarray) -> np.ndarray:
    """x: [1, C, H, W]; positions: flat indices into the [Ho, Wo] output grid. Returns [n, C*kh*kw]."""
    c, h, w = x.shape[1:]
    ho, wo = geom.out_hw(h, w)
    if geom.is_pointwise:
        return x[0].reshape(c, -1)[:, positions].T
    pt, pl, pb, pr = geom.pads
    xp = np.pad(x[0], ((0, 0), (pt, pb), (pl, pr)))
    kh, kw = geom.kernel
    dh, dw = geom.dilations
    eh, ew = (kh - 1) * dh + 1, (kw - 1) * dw + 1
    win = sliding_window_view(xp, (eh, ew), axis=(1, 2))  # [C, H', W', eh, ew]
    win = win[:, :: geom.strides[0], :: geom.strides[1], ::dh, ::dw][:, :ho, :wo]
    rows, cols = np.divmod(positions, wo)
    patches = win[:, rows, cols]  # [C, n, kh, kw]
    return np.ascontiguousarray(patches.transpose(1, 0, 2, 3).reshape(len(positions), c * kh * kw))


def n_positions(shape: tuple[int, ...], kind: str, geom: ConvGeom | None) -> int:
    if kind == "conv":
        assert geom is not None
        return int(np.prod(geom.out_hw(shape[2], shape[3])))
    return int(np.prod(shape[:-1]))


def choose_rows(n: int, k: int, seed: int, sample: int) -> np.ndarray:
    if k >= n:
        return np.arange(n)
    rng = np.random.default_rng([seed, sample])
    return np.sort(rng.choice(n, size=k, replace=False))


def tokens(x: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return x.reshape(-1, x.shape[-1])[rows]


def conv_out_rows(y: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return y[0].reshape(y.shape[1], -1)[:, rows].T


Extractor = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class Request:
    tensor: str
    extract: Extractor  # (array, row indices) -> [n, features]


def collect(graph: Graph, calib, indices: list[int], requests: dict[str, Request],
            rows_per_sample: Callable[[int, dict[str, np.ndarray]], np.ndarray], session=None) -> dict[str, np.ndarray]:
    """Run `graph` on the samples and gather rows for every request.

    rows_per_sample(sample, arrays) returns the row indices for that sample; it gets the captured arrays so the
    number of rows comes from the real tensors (shape inference is not always complete)."""
    tensors = sorted({r.tensor for r in requests.values()})
    model = runtime.with_outputs(graph.model, tensors, graph.value_infos())
    sess = session or runtime.make_session(model)
    out: dict[str, list[np.ndarray]] = {k: [] for k in requests}
    for i in indices:
        vals = dict(zip(tensors, sess.run(tensors, calib.sample(i))))
        rows = rows_per_sample(i, vals)
        for k, r in requests.items():
            out[k].append(r.extract(vals[r.tensor], rows).astype(np.float32))
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def linear_io_requests(g: Graph, lo: LinearOp, x_tensor: str, y_tensor: str) -> tuple[Request, Request, str, ConvGeom | None]:
    """Requests for (X, Y) rows of a linear op: X = its (unfolded) input, Y = its output."""
    if lo.kind == "conv":
        geom = ConvGeom.of(g, lo)
        return (Request(x_tensor, lambda a, r, gm=geom: unfold_at(a, gm, r)),
                Request(y_tensor, conv_out_rows), "conv", geom)
    return Request(x_tensor, tokens), Request(y_tensor, tokens), "tokens", None


def capture_xy(cur: Graph, base: Graph, lo: LinearOp, x_tensor: str, y_tensor: str, calib, indices: list[int],
               max_rows: int, seed: int, base_session=None) -> tuple[np.ndarray, np.ndarray]:
    """X from the current model (sequential fitting), Y from the base model, at identical rows."""
    rx, ry, kind, geom = linear_io_requests(cur, lo, x_tensor, y_tensor)
    k = max(1, -(-max_rows // max(1, len(indices))))

    def n_rows(vals: dict[str, np.ndarray]) -> int:
        if x_tensor in vals:
            a = vals[x_tensor]
            return int(np.prod(geom.out_hw(a.shape[2], a.shape[3]))) if kind == "conv" else int(np.prod(a.shape[:-1]))
        a = vals[y_tensor]
        return int(a.shape[2] * a.shape[3]) if kind == "conv" else int(np.prod(a.shape[:-1]))

    def rows(i: int, vals: dict[str, np.ndarray]) -> np.ndarray:
        return choose_rows(n_rows(vals), k, seed, i)

    if cur is base:
        both = collect(cur, calib, indices, {"x": rx, "y": ry}, rows)
        return both["x"], both["y"]
    x = collect(cur, calib, indices, {"x": rx}, rows)["x"]
    y = collect(base, calib, indices, {"y": ry}, rows)["y"]
    return x, y
