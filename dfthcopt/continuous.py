"""Joint continuous fit of (theta, w) on error_2^2, angles off-grid (theory.md Section 16)."""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from dfthcopt import encode, givens as gv, twobody as tb

N = 76


def fit(theta: np.ndarray, w: np.ndarray, edges: np.ndarray, target: tb.TwoBodyTarget, iters: int,
        *, every: int = 250, log=print) -> dict:
    """L-BFGS-B over (theta, w). theta: (R*B, N-1) radians. Returns final state and a trace."""
    t0 = time.time()
    R, B, C = w.shape
    nt = theta.size
    trace, n = [], [0]

    def fg(x):
        th = x[:nt].reshape(theta.shape)
        ev = tb.evaluate(gv.decode(th, edges).reshape(R, B, N), x[nt:].reshape(w.shape), target)
        gth = gv.angle_gradient(th, edges, ev.grad_u.reshape(R * B, N))
        return ev.E, np.concatenate([gth.ravel(), ev.grad_w.ravel()])

    def cb(xk):
        n[0] += 1
        if every and n[0] % every == 0:
            e = float(np.sqrt(fg(xk)[0]))
            trace.append((n[0], e))
            log(f"  it {n[0]:5d}: error_2 {e*1e3:.4f} mHa  [{time.time()-t0:.0f}s]")

    res = minimize(fg, np.concatenate([theta.ravel(), w.ravel()]), jac=True, method="L-BFGS-B", callback=cb,
                   options={"maxiter": iters, "maxcor": 30, "ftol": 1e-16, "gtol": 1e-14})
    return {"theta": res.x[:nt].reshape(theta.shape), "w": res.x[nt:].reshape(w.shape),
            "error_2": float(np.sqrt(res.fun)), "trace": trace, "message": str(res.message),
            "iterations": int(res.nit), "seconds": time.time() - t0}


def theta_from_vectors(u2: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Radians on the tree for unit vectors (R, B, N) -> (R*B, N-1)."""
    return np.pi * encode.tree_angles(u2.reshape(-1, u2.shape[-1]), edges)
