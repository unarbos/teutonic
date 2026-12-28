"""Token-level Fisher Gram-matrix (subspace Gauss-Newton) joint merge & scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

DEFAULT_FISHER_REL_RIDGE = 1e-3


@dataclass(frozen=True)
class FisherSolveResult:
    w_star: np.ndarray
    w_norm: np.ndarray
    share: np.ndarray
    vbar: np.ndarray
    eps: float
    valid: bool


def nnls_qp(
    A: np.ndarray,
    b: np.ndarray,
    *,
    tol: float = 1e-12,
    max_iter: Optional[int] = None,
) -> np.ndarray:
    """Exact active-set Lawson-Hanson NNLS for min_{w >= 0} 0.5 w^T A w - b^T w.

    Requires symmetric positive definite A (shape (M, M)) and b (shape (M,)).
    """
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    m = int(b.shape[0])
    if m == 0:
        return np.zeros((0,), dtype=np.float64)

    w = np.zeros((m,), dtype=np.float64)
    passive = np.zeros((m,), dtype=bool)
    scale = max(1.0, float(np.max(np.abs(b))))
    gtol = tol * scale
    limit = int(max_iter) if max_iter is not None else max(20, 10 * m)

    for _ in range(limit):
        grad = b - A @ w
        grad_masked = np.where(passive, -np.inf, grad)
        j = int(np.argmax(grad_masked))
        if not np.isfinite(grad_masked[j]) or grad_masked[j] <= gtol:
            break
        passive[j] = True

        for _inner in range(limit):
            idx = np.flatnonzero(passive)
            if idx.size == 0:
                w[:] = 0.0
                break
            A_pp = A[np.ix_(idx, idx)]
            b_p = b[idx]
            try:
                s_p = np.linalg.solve(A_pp, b_p)
            except np.linalg.LinAlgError:
                s_p, *_ = np.linalg.lstsq(A_pp, b_p, rcond=None)
            s = np.zeros((m,), dtype=np.float64)
            s[idx] = s_p

            if np.all(s[idx] > 0.0):
                w = s
                break

            bad = passive & (s <= 0.0)
            denom = w[bad] - s[bad]
            valid_denom = denom > 0.0
            if not np.any(valid_denom):
                w[bad] = 0.0
                passive[bad] = False
                continue
            step = float(np.min(w[bad][valid_denom] / denom[valid_denom]))
            w = w + step * (s - w)
            zero_mask = passive & (w <= 1e-15)
            passive[zero_mask] = False
            w[~passive] = 0.0

    w = np.maximum(0.0, w)
    return w


def solve_fisher_merge(
    v_tok_list: Sequence[np.ndarray],
    *,
    rel_ridge: float = DEFAULT_FISHER_REL_RIDGE,
) -> FisherSolveResult:
    """Solve token-level Fisher Gram-matrix NNLS for joint merge weights and credit shares.

    Scale invariant: rescaling any candidate's delta by c > 0 divides its
    coefficient by c, leaving the applied update and the credit shares unchanged.
    ``w_norm`` holds the applied coefficients (not normalized to sum to 1).

    Args:
        v_tok_list: Sequence of M 1D arrays, each of shape (N_tok,), where
            v_tok_list[k] = base_tok_A - cand_k_tok_A.
        rel_ridge: Relative ridge multiplier on the median diagonal of the
            per-candidate scale-normalized Gram matrix.
    """
    m = len(v_tok_list)
    if m == 0:
        z = np.zeros((0,), dtype=np.float64)
        return FisherSolveResult(w_star=z, w_norm=z, share=z, vbar=z, eps=0.0, valid=False)

    V = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in v_tok_list], axis=1)
    n_tok = int(V.shape[0])
    if n_tok == 0:
        z = np.zeros((m,), dtype=np.float64)
        return FisherSolveResult(w_star=z, w_norm=z, share=z, vbar=z, eps=0.0, valid=False)

    G = (V.T @ V) / float(n_tok)
    vbar = V.mean(axis=0)

    # Solve in per-candidate scale-normalized coordinates u_k = w_k * n_k, where
    # n_k = sqrt(G_kk) is the RMS token loss drop of candidate k. Rescaling a
    # candidate's delta by c > 0 scales n_k by c and leaves the normalized system
    # unchanged, so the applied update w_k * Delta_k is invariant to it.
    norms = np.sqrt(np.maximum(np.diag(G), 0.0))
    live = norms > 0.0
    safe = np.where(live, norms, 1.0)
    G_hat = G / np.outer(safe, safe)
    b_hat = np.where(live, vbar / safe, 0.0)
    # Robust ridge from the median normalized diagonal (1.0 for every nonzero
    # candidate), so one huge-loss-spike submission cannot inflate eps.
    eps = float(rel_ridge) * float(np.median(np.diag(G_hat)[live])) if np.any(live) else 1e-9

    def finish(w_star: np.ndarray, valid_direction: bool) -> FisherSolveResult:
        w_sum = float(w_star.sum())
        if not valid_direction or not np.isfinite(w_sum) or w_sum <= 0.0:
            z = np.zeros((m,), dtype=np.float64)
            return FisherSolveResult(w_star=w_star, w_norm=z, share=z, vbar=vbar, eps=eps, valid=False)
        # Apply the Fisher coefficients directly (the Split-A line search picks
        # the step size) instead of normalizing by sum(w*), which is scale dependent.
        w_norm = w_star.copy()
        contrib = np.maximum(0.0, w_star * vbar)
        c_sum = float(contrib.sum())
        if not np.isfinite(c_sum) or c_sum <= 0.0:
            z = np.zeros((m,), dtype=np.float64)
            return FisherSolveResult(w_star=w_star, w_norm=w_norm, share=z, vbar=vbar, eps=eps, valid=False)
        share = contrib / c_sum
        return FisherSolveResult(
            w_star=w_star,
            w_norm=w_norm,
            share=share,
            vbar=vbar,
            eps=eps,
            valid=True,
        )

    if m == 1:
        if float(vbar[0]) <= 0.0 or not bool(live[0]):
            return finish(np.zeros((1,), dtype=np.float64), False)
        u = float(b_hat[0]) / float(G_hat[0, 0] + eps)
        return finish(np.array([u / float(safe[0])], dtype=np.float64), True)

    A = G_hat + eps * np.eye(m, dtype=np.float64)
    # Zero-norm candidates carry no direction: keep them out of the solve.
    dead = ~live
    if np.any(dead):
        A[dead, :] = 0.0
        A[:, dead] = 0.0
        A[dead, dead] = 1.0
    u_star = nnls_qp(A, b_hat)
    u_star[dead] = 0.0
    return finish(u_star / safe, True)
