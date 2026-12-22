"""Fast exact two-body residual error_2 and its gradients (theory.md Section 14.1).

The verifier forms the N^4 tensor ``sum_(rho c) X (x) X - T`` with
``T = (pq|rs) + (S (x) I + I (x) S)/2``. Both terms are symmetric under p<->q and
r<->s, so in packed lower-triangle coordinates scaled by ``sqrt(c_pq)``
(c = 1 on the diagonal, 2 off it) the full Frobenius norm is Euclidean:

    E = error_2^2 = ||Xt^T Xt - Tt||_F^2 = ||M||_F^2 - 2 <Xt Tt, Xt> + ||Tt||_F^2,
    M = Xt Xt^T  (RC x RC),

where the rows of ``Xt`` (RC x P, P = N(N+1)/2) are the packed, scaled X^(rho c).
The cost is O(RC P^2) instead of O(RC N^4), with no N^4 allocation. Gradients:

    dE/dXt = 4 (M Xt - Xt Tt)
    dE/dw_(rho b c) = <dE/dXt_(rho c), K_(rho b)>,   K_(rho b) = packed sqrt(c) u u^T
    dE/du_(rho b)   = (A + A^T) u,   A = lower-triangular unpack of sum_c w (dE/dXt) * sqrt(c)

X is built from the lower triangle, as the verifier symmetrizes it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TwoBodyTarget:
    """The packed, scaled target Tt and its squared norm."""

    num_orbitals: int
    rows: np.ndarray
    cols: np.ndarray
    scale: np.ndarray       # sqrt(c_pq), length P
    Tt: np.ndarray          # (P, P) float64
    norm2: float            # ||T||_F^2 over all N^4 entries

    @classmethod
    def from_inputs(cls, inputs) -> "TwoBodyTarget":
        tei = np.asarray(inputs.ref["tei"])
        S = np.asarray(inputs.S, dtype=np.float64)
        n = tei.shape[0]
        rows, cols = np.tril_indices(n)
        scale = np.where(rows == cols, 1.0, np.sqrt(2.0))
        T = tei[rows[:, None], cols[:, None], rows[None, :], cols[None, :]].astype(np.float64)
        diag = (rows == cols).astype(np.float64)
        Spq = S[rows, cols]
        T += 0.5 * (Spq[:, None] * diag[None, :] + diag[:, None] * Spq[None, :])
        Tt = T * scale[:, None] * scale[None, :]
        return cls(n, rows, cols, scale, Tt, float(np.sum(Tt * Tt)))


def packed_outer(u: np.ndarray, target: TwoBodyTarget) -> np.ndarray:
    """K = sqrt(c_pq) u_p u_q on the lower triangle, for every row of u (..., N) -> (..., P)."""
    return u[..., target.rows] * u[..., target.cols] * target.scale


def normalize(u: np.ndarray) -> np.ndarray:
    return u / np.linalg.norm(u, axis=-1, keepdims=True)


def build_xt(K: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Xt (R*C, P) from K (R, B, P) and w (R, B, C)."""
    R, B, P = K.shape
    C = w.shape[2]
    return np.einsum("rbc,rbp->rcp", w, K, optimize=True).reshape(R * C, P)


def energy_from_xt(Xt: np.ndarray, target: TwoBodyTarget) -> tuple[float, np.ndarray, np.ndarray]:
    """(E, M, Y) with M = Xt Xt^T and Y = Xt Tt."""
    M = Xt @ Xt.T
    Y = Xt @ target.Tt
    E = float(np.sum(M * M) - 2.0 * np.sum(Y * Xt) + target.norm2)
    return E, M, Y


def error2(u2: np.ndarray, w: np.ndarray, target: TwoBodyTarget) -> float:
    """error_2 (Hartree) for two-body vectors u2 (R, B, N) and weights w (R, B, C)."""
    K = packed_outer(normalize(u2), target)
    E, _, _ = energy_from_xt(build_xt(K, w), target)
    return float(np.sqrt(max(E, 0.0)))


@dataclass
class Evaluation:
    E: float
    error_2: float
    grad_w: np.ndarray | None = None   # (R, B, C)
    grad_u: np.ndarray | None = None   # (R, B, N), w.r.t. the unit vectors


def evaluate(u2: np.ndarray, w: np.ndarray, target: TwoBodyTarget, *,
             want_w: bool = True, want_u: bool = True) -> Evaluation:
    """E = error_2^2 and its gradients with respect to w and the (unit) vectors u2."""
    u = normalize(np.asarray(u2, dtype=np.float64))
    w = np.asarray(w, dtype=np.float64)
    R, B, N = u.shape
    C = w.shape[2]
    K = packed_outer(u, target)
    Xt = build_xt(K, w)
    E, M, Y = energy_from_xt(Xt, target)
    out = Evaluation(E=E, error_2=float(np.sqrt(max(E, 0.0))))
    if not (want_w or want_u):
        return out
    G = (4.0 * (M @ Xt - Y)).reshape(R, C, -1)          # dE/dXt
    if want_w:
        out.grad_w = np.einsum("rbp,rcp->rbc", K, G, optimize=True)
    if want_u:
        gK = np.einsum("rbc,rcp->rbp", w, G, optimize=True) * target.scale
        A = np.zeros((R, B, N, N))
        A[:, :, target.rows, target.cols] = gK
        out.grad_u = np.einsum("rbpq,rbq->rbp", A + np.swapaxes(A, -1, -2), u, optimize=True)
    return out
