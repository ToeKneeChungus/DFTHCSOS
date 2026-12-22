"""Fresh continuous DF-THC fits from the rank-bound eigenmatrices (theory.md Section 16.3).

Initialization at shape (R, B, C):
  1. The top R*C eigenpairs (l_k, v_k) of the packed target Tt give the optimal
     rank-RC PSD approximation: X_k = sqrt(l_k) * unpack(v_k).
  2. Group them into R groups of C (``grouping``: "consecutive" by eigenvalue, or
     "interleaved" k, k+R, k+2R, ...).
  3. Per group, a B-vector dictionary: weighted k-means of the X's eigenvectors on
     projector space (sign-invariant), weights |eigenvalue|.
  4. w by linear least squares X_c ~ sum_b w_b u_b u_b^T (packed, scaled).
Then the joint continuous L-BFGS on the true error_2^2 (``continuous.fit``).
"""

from __future__ import annotations

import numpy as np

from dfthcopt import twobody as tb
from dfthcopt.paths import CACHE_DIR

N = 76


def load_eig(target: tb.TwoBodyTarget, count: int) -> tuple[np.ndarray, np.ndarray]:
    path = CACHE_DIR / "df_eig.npz"
    if path.is_file():
        z = np.load(path)
        if z["lam"].size >= count:
            return z["lam"][:count], z["vec"][:, :count]
    lam, vec = np.linalg.eigh(target.Tt)
    order = np.argsort(-lam)[:max(count, 2000)]
    np.savez(path, lam=lam[order], vec=vec[:, order])
    return lam[order][:count], vec[:, order][:, :count]


def unpack(x: np.ndarray, target: tb.TwoBodyTarget) -> np.ndarray:
    """Packed, scaled vector -> symmetric N x N matrix."""
    M = np.zeros((target.num_orbitals,) * 2)
    M[target.rows, target.cols] = x / target.scale
    return M + M.T - np.diag(np.diag(M))


def _dictionary(mats: list[np.ndarray], B: int, target, rng, iters: int = 15) -> np.ndarray:
    vecs, weights = [], []
    for X in mats:
        ev, U = np.linalg.eigh(X)
        vecs.append(U.T)
        weights.append(np.abs(ev))
    V = np.concatenate(vecs)
    wts = np.concatenate(weights)
    K = tb.packed_outer(V, target)                       # unit-norm projector coordinates
    if V.shape[0] <= B:
        extra = rng.standard_normal((B - V.shape[0], N))
        return tb.normalize(np.concatenate([V, extra]))
    centers = K[rng.choice(len(K), B, replace=False, p=wts / wts.sum())]
    for _ in range(iters):
        assign = np.argmax(K @ centers.T, axis=1)
        for b in range(B):
            members = assign == b
            if members.any():
                centers[b] = (wts[members, None] * K[members]).sum(0)
            centers[b] /= np.linalg.norm(centers[b]) or 1.0
    U = np.empty((B, N))
    for b in range(B):
        ev, vec = np.linalg.eigh(unpack(centers[b], target))
        U[b] = vec[:, np.argmax(ev)]
    return U


def df_init(target: tb.TwoBodyTarget, R: int, B: int, C: int, *, grouping: str = "consecutive",
            seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    lam, vec = load_eig(target, R * C)
    lam = np.clip(lam, 0.0, None)
    Xs = [unpack(np.sqrt(lam[k]) * vec[:, k], target) for k in range(R * C)]
    if grouping == "consecutive":
        groups = [list(range(r * C, (r + 1) * C)) for r in range(R)]
    elif grouping == "interleaved":
        groups = [list(range(r, R * C, R)) for r in range(R)]
    else:
        raise ValueError(grouping)
    u2 = np.empty((R, B, N))
    w = np.empty((R, B, C))
    for r, idx in enumerate(groups):
        mats = [Xs[k] for k in idx]
        U = _dictionary(mats, B, target, rng)
        Kr = tb.packed_outer(U, target)                  # (B, P)
        Y = np.stack([m[target.rows, target.cols] * target.scale for m in mats])  # (C, P)
        w[r] = np.linalg.lstsq(Kr.T, Y.T, rcond=None)[0]
        u2[r] = U
    return u2, w
