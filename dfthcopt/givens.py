"""Givens-tree decoding with reverse-mode gradients (theory.md Section 14.2).

``decode`` reproduces ``dfthc_math.reconstruct_u_vectors`` bit for bit: the same
rotation order and the same float64 operations. ``angle_gradient`` backpropagates
dE/du through the rotations to dE/dtheta_t (radians), for all rows at once.
"""

from __future__ import annotations

import numpy as np


def word_angles(words: np.ndarray, brot: int) -> np.ndarray:
    """theta (radians) = pi * word / 2**(brot - 1), as the verifier decodes."""
    return np.pi * (np.asarray(words, dtype=np.float64) / (1 << (brot - 1)))


def decode(theta: np.ndarray, edges: np.ndarray, *, keep_states: bool = False):
    """Unit vectors (rows, N) from angles (rows, N-1); optionally the pre-rotation states."""
    theta = np.asarray(theta, dtype=np.float64)
    rows, num_angles = theta.shape
    v = np.zeros((rows, num_angles + 1))
    v[:, 0] = 1.0
    states = np.empty((num_angles, rows, 2)) if keep_states else None
    cos, sin = np.cos(theta), np.sin(theta)
    for t, (p, c) in enumerate(edges):
        vp, vc = v[:, p].copy(), v[:, c].copy()
        if keep_states:
            states[t, :, 0], states[t, :, 1] = vp, vc
        v[:, p] = cos[:, t] * vp - sin[:, t] * vc
        v[:, c] = sin[:, t] * vp + cos[:, t] * vc
    return (v, states) if keep_states else v


def decode_words(words: np.ndarray, edges: np.ndarray, brot: int) -> np.ndarray:
    return decode(word_angles(words, brot), edges)


def angle_gradient(theta: np.ndarray, edges: np.ndarray, grad_u: np.ndarray) -> np.ndarray:
    """dE/dtheta (rows, N-1) given dE/du (rows, N) at u = decode(theta)."""
    theta = np.asarray(theta, dtype=np.float64)
    _, states = decode(theta, edges, keep_states=True)
    adj = np.array(grad_u, dtype=np.float64, copy=True)
    out = np.empty_like(theta)
    cos, sin = np.cos(theta), np.sin(theta)
    for t in range(len(edges) - 1, -1, -1):
        p, c = edges[t]
        vp, vc = states[t, :, 0], states[t, :, 1]
        ap, ac = adj[:, p].copy(), adj[:, c].copy()
        # v'_p = cos vp - sin vc ; v'_c = sin vp + cos vc
        out[:, t] = ap * (-sin[:, t] * vp - cos[:, t] * vc) + ac * (cos[:, t] * vp - sin[:, t] * vc)
        adj[:, p] = cos[:, t] * ap + sin[:, t] * ac
        adj[:, c] = -sin[:, t] * ap + cos[:, t] * ac
    return out
