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
