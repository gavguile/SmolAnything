"""Numerical core: ridge least squares, importance, principal directions, coverage."""

from __future__ import annotations

import numpy as np

RIDGE = 1e-5  # chosen on DA3: smaller λ lowers error without overfitting (held-out ≈ search)
ENERGY = 0.99


def ridge(X: np.ndarray, Y: np.ndarray, lam: float = RIDGE) -> tuple[np.ndarray, np.ndarray]:
    """Solve min ||X W + b - Y||² + λ' ||W||² with λ' = lam · mean(diag(XᵀX)) (bias not regularized)."""
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    mx = X.mean(axis=0)
    my = Y.mean(axis=0)
    Xc = X - mx
    G = Xc.T @ Xc
    reg = lam * max(float(np.mean(np.diag(G))), 1e-12)
    G[np.diag_indices_from(G)] += reg
    R = Xc.T @ (Y - my)
    try:
        W = np.linalg.solve(G, R)
    except np.linalg.LinAlgError:
        W = np.linalg.lstsq(G, R, rcond=None)[0]
    b = my - mx @ W
    return W, b


def select_channels(X: np.ndarray, Y: np.ndarray, k: int, group: int = 1, lam: float = RIDGE) -> np.ndarray:
    """Least-squares backward elimination: keep k channels of X (each `group` adjacent columns) so that the
    ridge refit of Y on the kept channels loses as little as possible.

    Starting from all channels, repeatedly remove the channel whose removal increases the residual least.
    For the regularized normal equations with inverse Gram matrix P and solution B = P C, removing column
    group g raises the residual by tr(B_gᵀ (P_gg)⁻¹ B_g); P and B are then downdated in closed form.
    """
    X = X.astype(np.float64)
    Y = Y.astype(np.float64)
    Xc = X - X.mean(axis=0)
    Yc = Y - Y.mean(axis=0)
    G = Xc.T @ Xc
    G[np.diag_indices_from(G)] += lam * max(float(np.mean(np.diag(G))), 1e-12)
    P = np.linalg.inv(G)
    B = P @ (Xc.T @ Yc)
    n = X.shape[1] // group
    alive = np.ones(n, dtype=bool)
    cols = np.arange(n * group).reshape(n, group)
    for _ in range(n - k):
        idx = np.flatnonzero(alive)
        if group == 1:
            d = np.diag(P)[idx]
            cost = (B[idx] ** 2).sum(axis=1) / d
        else:
            gc = cols[idx]  # [m, group]
            Pgg_all = P[gc[:, :, None], gc[:, None, :]]  # [m, group, group]
            Bg_all = B[gc]  # [m, group, outputs]
            cost = (Bg_all * np.linalg.solve(Pgg_all, Bg_all)).sum(axis=(1, 2))
        j = idx[int(np.argmin(cost))]
        g = cols[j]
        Pgg = P[np.ix_(g, g)]
        Pg = P[:, g]
        inv = np.linalg.inv(Pgg)
        B -= Pg @ (inv @ B[g])
        P -= Pg @ inv @ Pg.T
        alive[j] = False
        P[g, :] = 0.0
        P[:, g] = 0.0
        B[g] = 0.0
    return np.flatnonzero(alive)


def relative_error(Y_hat: np.ndarray, Y: np.ndarray) -> float:
    Y = Y.astype(np.float64)
    return float(np.linalg.norm(Y_hat.astype(np.float64) - Y) / max(np.linalg.norm(Y), 1e-12))


def principal_directions(Y: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Top-r principal directions of Y's rows. Returns (U [features, r], mean [features])."""
    Y = Y.astype(np.float64)
    mu = Y.mean(axis=0)
    Yc = Y - mu
    C = Yc.T @ Yc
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
    X = X.astype(np.float64)
    Xc = X - X.mean(axis=0)
    vals = np.linalg.eigvalsh(Xc.T @ Xc)
    return effective_rank(vals) / X.shape[1]


def weight_spectrum_rank(W: np.ndarray) -> int:
    """Effective rank (99% energy) of a weight matrix [in, out]."""
    s = np.linalg.svd(W.astype(np.float64), compute_uv=False)
    return effective_rank(s**2)
