"""Numerical core: ridge least squares, channel selection, principal directions, coverage.

Everything works on second-order statistics (means, XᵀX, XᵀY, ||Y||²) accumulated in row chunks, so large
activation matrices (e.g. 50,000 rows × 3,456 unfolded conv columns) are never copied to float64 as a whole.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

RIDGE = 1e-5  # chosen on DA3: smaller λ lowers error without overfitting (held-out ≈ search)
ENERGY = 0.99
CHUNK = 4096


@dataclass
class Stats:
    """Centred second-order statistics of a regression X → Y."""

    n: int
    mx: np.ndarray
    my: np.ndarray
    G: np.ndarray  # centred XᵀX
    R: np.ndarray  # centred XᵀY
    syy: float  # centred ||Y||²
    yy: float  # uncentred ||Y||² (denominator of the relative error)

    def sub(self, cols: np.ndarray) -> Stats:
        return Stats(self.n, self.mx[cols], self.my, self.G[np.ix_(cols, cols)], self.R[cols], self.syy, self.yy)


class StatsAccumulator:
    """Accumulates the statistics of a regression X → Y from row blocks, so X is never stored as a whole."""

    def __init__(self):
        self.n = 0
        self.sx = self.sy = self.G = self.R = None
        self.yy = 0.0

    def add(self, X: np.ndarray, Y: np.ndarray) -> None:
        for s in range(0, len(X), CHUNK):
            x = X[s:s + CHUNK].astype(np.float64)
            y = Y[s:s + CHUNK].astype(np.float64)
            if self.G is None:
                self.sx, self.sy = np.zeros(x.shape[1]), np.zeros(y.shape[1])
                self.G, self.R = np.zeros((x.shape[1],) * 2), np.zeros((x.shape[1], y.shape[1]))
            self.n += len(x)
            self.sx += x.sum(0)
            self.sy += y.sum(0)
            self.G += x.T @ x
            self.R += x.T @ y
            self.yy += float((y * y).sum())

    def result(self) -> Stats:
        n = self.n
        mx, my = self.sx / n, self.sy / n
        return Stats(n, mx, my, self.G - n * np.outer(mx, mx), self.R - n * np.outer(mx, my),
                     self.yy - n * float(my @ my), self.yy)


def stats(X: np.ndarray, Y: np.ndarray) -> Stats:
    n, dx = X.shape
    dy = Y.shape[1]
    sx = np.zeros(dx)
    sy = np.zeros(dy)
    G = np.zeros((dx, dx))
    R = np.zeros((dx, dy))
    yy = 0.0
    for s in range(0, n, CHUNK):
        x = X[s:s + CHUNK].astype(np.float64)
        y = Y[s:s + CHUNK].astype(np.float64)
        sx += x.sum(0)
        sy += y.sum(0)
        G += x.T @ x
        R += x.T @ y
        yy += float((y * y).sum())
    mx, my = sx / n, sy / n
    G -= n * np.outer(mx, mx)
    R -= n * np.outer(mx, my)
    syy = yy - n * float(my @ my)
    return Stats(n, mx, my, G, R, syy, yy)


def _regularized(G: np.ndarray, lam: float) -> np.ndarray:
    G = G.copy()
    G[np.diag_indices_from(G)] += lam * max(float(np.mean(np.diag(G))), 1e-12)
    return G


def ridge_stats(S: Stats, lam: float = RIDGE) -> tuple[np.ndarray, np.ndarray]:
    G = _regularized(S.G, lam)
    try:
        W = np.linalg.solve(G, S.R)
    except np.linalg.LinAlgError:
        W = np.linalg.lstsq(G, S.R, rcond=None)[0]
    return W, S.my - S.mx @ W


def residual_stats(S: Stats, W: np.ndarray) -> float:
    """Relative error ||X W + b − Y|| / ||Y|| of the least-squares fit W (with its optimal bias)."""
    sse = S.syy - 2.0 * float(np.sum(W * S.R)) + float(np.sum(W * (S.G @ W)))
    return float(np.sqrt(max(sse, 0.0) / max(S.yy, 1e-24)))


def ridge(X: np.ndarray, Y: np.ndarray, lam: float = RIDGE) -> tuple[np.ndarray, np.ndarray]:
    """Solve min ||X W + b - Y||² + λ' ||W||² with λ' = lam · mean(diag(XᵀX)) (bias not regularized)."""
    return ridge_stats(stats(X, Y), lam)


def select_channels_stats(S: Stats, k: int, group: int = 1, lam: float = RIDGE) -> np.ndarray:
    """Least-squares backward elimination: keep k channels (each `group` adjacent columns) so that the
    ridge refit of Y on the kept channels loses as little as possible.

    Starting from all channels, repeatedly remove the channel whose removal increases the residual least.
    For the regularized normal equations with inverse Gram matrix P and solution B = P C, removing column
    group g raises the residual by tr(B_gᵀ (P_gg)⁻¹ B_g); P and B are then downdated in closed form.
    """
    P = np.linalg.inv(_regularized(S.G, lam))
    B = P @ S.R
    n = S.G.shape[0] // group
    alive = np.ones(n, dtype=bool)
    cols = np.arange(n * group).reshape(n, group)
    for _ in range(n - k):
        idx = np.flatnonzero(alive)
        if group == 1:
            cost = (B[idx] ** 2).sum(axis=1) / np.diag(P)[idx]
        else:
            gc = cols[idx]  # [m, group]
            Pgg_all = P[gc[:, :, None], gc[:, None, :]]  # [m, group, group]
            Bg_all = B[gc]  # [m, group, outputs]
            cost = (Bg_all * np.linalg.solve(Pgg_all, Bg_all)).sum(axis=(1, 2))
        j = idx[int(np.argmin(cost))]
        g = cols[j]
        Pg = P[:, g]
        inv = np.linalg.inv(P[np.ix_(g, g)])
        B -= Pg @ (inv @ B[g])
        P -= Pg @ inv @ Pg.T
        alive[j] = False
        P[g, :] = 0.0
        P[:, g] = 0.0
        B[g] = 0.0
    return np.flatnonzero(alive)


def select_channels(X: np.ndarray, Y: np.ndarray, k: int, group: int = 1, lam: float = RIDGE) -> np.ndarray:
    return select_channels_stats(stats(X, Y), k, group, lam)


def relative_error(Y_hat: np.ndarray, Y: np.ndarray) -> float:
    num = den = 0.0
    for s in range(0, len(Y), CHUNK):
        y = Y[s:s + CHUNK].astype(np.float64)
        d = Y_hat[s:s + CHUNK].astype(np.float64) - y
        num += float((d * d).sum())
        den += float((y * y).sum())
    return float(np.sqrt(num / max(den, 1e-24)))


def gram(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Centred YᵀY and mean of Y's rows, in chunks."""
    d = Y.shape[1]
    s = np.zeros(d)
    C = np.zeros((d, d))
    for i in range(0, len(Y), CHUNK):
        y = Y[i:i + CHUNK].astype(np.float64)
        s += y.sum(0)
        C += y.T @ y
    mu = s / len(Y)
    return C - len(Y) * np.outer(mu, mu), mu, len(Y)


def principal_directions(Y: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-r principal directions of Y's rows. Returns (U [features, r], mean [features])."""
    C, mu, _ = gram(Y)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1][:r]
    return vecs[:, order], mu


def effective_rank(values: np.ndarray, energy: float = ENERGY) -> int:
    """Number of the largest values (squared singular values / eigenvalues) needed for `energy` of the total."""
    v = np.sort(np.clip(values, 0, None))[::-1]
    total = v.sum()
    if total <= 0:
        return 0
    return int(np.searchsorted(np.cumsum(v) / total, energy) + 1)


def coverage(X: np.ndarray) -> float:
    """Effective rank of X's centred rows at 99% energy, divided by the column count."""
    C, _, _ = gram(X)
    return effective_rank(np.linalg.eigvalsh(C)) / X.shape[1]


def weight_spectrum_rank(W: np.ndarray) -> int:
    """Effective rank (99% energy) of a weight matrix [in, out]."""
    s = np.linalg.svd(W.astype(np.float64), compute_uv=False)
    return effective_rank(s**2)
