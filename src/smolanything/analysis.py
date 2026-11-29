"""Signals for the report: weight spectra, activation statistics, branch ablations."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from . import metrics, runtime
from . import transforms as T
from .fitting import effective_rank
from .graph import Graph
from .regions import Region, linear_from_info, linear_op

ROWS_PER_SAMPLE = 256
TENSORS_PER_PASS = 24
GRAM_BUDGET_BYTES = 2 * 1024**3  # Gram matrices kept in memory per activation pass


class _Acc:
    """Streaming statistics of a tensor's rows (channels = last axis, or axis 1 for NCHW)."""

    def __init__(self, layout: str, gram: bool):
        self.layout = layout
        self.want_gram = gram
        self.n = 0
        self.sum = None
        self.sumsq = None
        self.gram = None
        self.norm_sum = 0.0

    def add(self, a: np.ndarray, rows_fn) -> None:
        if self.layout == "auto":
            self.layout = "nchw" if a.ndim == 4 else "last"
        if self.layout == "nchw":
            x = a[0].reshape(a.shape[1], -1).T
        else:
            x = a.reshape(-1, a.shape[-1])
        x = x[rows_fn(len(x))].astype(np.float64)
        if self.sum is None:
            d = x.shape[1]
            self.sum = np.zeros(d)
            self.sumsq = np.zeros(d)
            if self.want_gram:
                self.gram = np.zeros((d, d))
        self.n += len(x)
        self.sum += x.sum(0)
        self.sumsq += (x**2).sum(0)
        self.norm_sum += float(np.linalg.norm(x, axis=1).sum())
        if self.want_gram:
            self.gram += x.T @ x

    def finish(self) -> None:
        """Reduce the Gram matrix to its covariance eigenvalues and free it."""
        if self.want_gram and self.gram is not None:
            mu = self.sum / self.n
            self._eigs = np.linalg.eigvalsh(self.gram / self.n - np.outer(mu, mu))
            self.gram = None

    def rms(self) -> np.ndarray:
        return np.sqrt(self.sumsq / max(self.n, 1))

    def cov_eigs(self) -> np.ndarray:
        if self.gram is not None:
            self.finish()
        return self._eigs

    def mean_norm(self) -> float:
        return self.norm_sum / max(self.n, 1)


def _layout(g: Graph, lo) -> str:
    return "nchw" if lo.kind == "conv" else "last"


def stream_stats(g: Graph, calib, indices: list[int], wanted: dict[str, tuple[str, bool]],
                 progress: Callable[[str], None] | None = None) -> dict[str, _Acc]:
    """wanted: tensor -> (layout, need gram). Runs the model in passes of TENSORS_PER_PASS extra outputs."""
    names = sorted(wanted)
    accs = {t: _Acc(*wanted[t]) for t in names}

    def gram_bytes(t: str) -> int:
        layout, need = wanted[t]
        if not need:
            return 0
        shape = g.shape(t)
        if shape is None:
            d = 4096  # unknown: assume a wide tensor
        else:
            d = shape[1] if (layout == "nchw" or (layout == "auto" and len(shape) == 4)) else shape[-1]
        return 8 * d * d

    groups: list[list[str]] = [[]]
    used = 0
    for t in names:
        b = gram_bytes(t)
        if groups[-1] and (len(groups[-1]) >= TENSORS_PER_PASS or used + b > GRAM_BUDGET_BYTES):
            groups.append([])
            used = 0
        groups[-1].append(t)
        used += b
    for k, group in enumerate(groups, 1):
        if progress:
            progress(f"activation pass {k}/{len(groups)}")
        sess = runtime.make_session(runtime.with_outputs(g.model, group, g.value_infos()))
        for i in indices:
            vals = sess.run(group, calib.sample(i))
            rng = np.random.default_rng([7, i])

            def rows_fn(n: int, rng=rng) -> np.ndarray:
                return np.sort(rng.choice(n, size=min(n, ROWS_PER_SAMPLE), replace=False))

            for t, v in zip(group, vals):
                accs[t].add(v, rows_fn)
        del sess
        for t in group:  # keep only what the report needs once a pass is done
            accs[t].finish()
    return accs


def analyze(ws, progress: Callable[[str], None] | None = None) -> dict:
    g = ws.base
    calib = ws.calib
    quick = ws.splits.quick
    regions = ws.regions
    wanted: dict[str, tuple[str, bool]] = {}

    def want(t: str, layout: str, gram: bool) -> None:
        old = wanted.get(t)
        wanted[t] = (layout, gram or (old[1] if old else False))

    lin = {}
    for r in regions:
        if r.level == "linear":
            lo = linear_from_info(r.info)
            lin[r.id] = lo
            want(lo.input, _layout(g, lo), True)
            want(lo.output, _layout(g, lo), True)
        elif r.level == "pair":
            a = linear_op(g, g.node_by_name[r.info["a"]])
            want(r.info["hidden_tensor"], _layout(g, a), False)
        else:
            want(r.info["skip"], "auto", False)
            want(r.info["branch_output"], "auto", False)
    accs = stream_stats(g, calib, quick, wanted, progress)

    out: dict[str, dict] = {}
    for r in regions:
        if r.level == "linear":
            lo = lin[r.id]
            W = T.get_w(g, lo)
            s = np.linalg.svd(W, compute_uv=False)
            col_norm = np.linalg.norm(W, axis=0)
            xin, yout = accs[lo.input], accs[lo.output]
            d_in = len(xin.sum)
            max_rank = min(W.shape)
            out[r.id] = {
                "weight_rank": effective_rank(s**2),
                "max_rank": max_rank,
                "output_rank": effective_rank(yout.cov_eigs()),
                "out_features": lo.out_features,
                "input_coverage": effective_rank(xin.cov_eigs()) / d_in,
                "out_norm_p10_p90": [float(np.percentile(col_norm, 10)), float(np.percentile(col_norm, 90))],
                "kind": lo.kind,
            }
        elif r.level == "pair":
            a = linear_op(g, g.node_by_name[r.info["a"]])
            b = linear_op(g, g.node_by_name[r.info["b"]])
            hidden = a.out_features
            kk = int(np.prod(b.kernel)) if b.kind == "conv" else 1
            Wb = T.get_w(g, b)
            w_norm = np.linalg.norm(Wb.reshape(hidden, kk, -1), axis=(1, 2))
            rms = accs[r.info["hidden_tensor"]].rms()
            imp = w_norm * rms
            order = np.sort(imp)[::-1]
            cum = np.cumsum(order) / max(order.sum(), 1e-12)
            dead = int((rms < 1e-3 * max(float(np.median(rms)), 1e-12)).sum())
            out[r.id] = {
                "hidden": hidden,
                "channels_for_50_90_99": [int(np.searchsorted(cum, q) + 1) for q in (0.5, 0.9, 0.99)],
                "dead_channels": dead,
                "importance_gini": float(_gini(imp)),
            }
        else:
            skip = accs[r.info["skip"]]
            br = accs[r.info["branch_output"]]
            out[r.id] = {"branch_to_skip": br.mean_norm() / max(skip.mean_norm(), 1e-12)}

    # Branch ablations on the quick subset.
    ref = ws.reference("quick")
    names = ws.output_names()
    branches = [r for r in regions if r.level == "branch"]
    for k, r in enumerate(branches, 1):
        if progress:
            progress(f"ablation {k}/{len(branches)} ({r.id})")
        g2 = g.copy()
        T.apply(g2, r, T.Fitted("remove"))
        errs = metrics.per_sample_errors(g2, calib, quick, names, ref)
        out[r.id]["ablation_error"] = metrics.global_error(errs)
    return out


def _gini(x: np.ndarray) -> float:
    x = np.sort(np.abs(x))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))
