"""Givens trees and angle-word encoding (theory.md Section 5).

Self-contained equivalents of ``starter_kit/starter/task2_angles/{trees,encode}.py``
(those import the starter kit's multi-system verifier copy). Decoding always
uses the competition verifier's ``reconstruct_u_vectors``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from dfthcopt.paths import import_verifier

import_verifier()
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402


# ---------------------------------------------------------------------------
# Trees
# ---------------------------------------------------------------------------


def path_tree_edges(num_orbitals: int) -> npt.NDArray[np.int64]:
    """(0, 1), (1, 2), ..., (N - 2, N - 1)."""
    return np.column_stack((np.arange(num_orbitals - 1), np.arange(1, num_orbitals))).astype(np.int64)


def log_depth_tree_edges(num_orbitals: int) -> npt.NDArray[np.int64]:
    """The log-depth binary tree used by the baseline (breadth-first edge order)."""
    edges: list[tuple[int, int]] = []
    level, depth = [0], 0
    while len(edges) < num_orbitals - 1:
        next_level = []
        for label in level:
            next_level.append(label)
            right = label + (1 << depth)
            if right < num_orbitals:
                edges.append((label, right))
                next_level.append(right)
        level, depth = next_level, depth + 1
    return np.asarray(edges, dtype=np.int64).reshape(-1, 2)


TREES = {"log_depth": log_depth_tree_edges, "path": path_tree_edges}


def check_tree(tree_edges: npt.ArrayLike, num_orbitals: int) -> np.ndarray:
    """Validate a rooted, parent-before-child spanning tree (the verifier's rule)."""
    edges = np.asarray(tree_edges, dtype=np.int64)
    if edges.shape != (num_orbitals - 1, 2):
        raise ValueError(f"tree_edges must have shape ({num_orbitals - 1}, 2)")
    visited = {0}
    for parent, child in edges:
        if parent not in visited or child in visited:
            raise ValueError("tree_edges must form a tree rooted at 0 in parent-before-child order")
        visited.add(int(child))
    return edges


def tree_angles(vectors: npt.ArrayLike, tree_edges: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """theta / pi in [0, 2) such that the tree maps e_0 to each (normalized) row."""
    u = np.array(vectors, dtype=np.float64, ndmin=2)
    edges = np.asarray(tree_edges, dtype=np.int64)
    num_vectors, num_orbitals = u.shape
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    theta = np.zeros((num_vectors, num_orbitals - 1))
    for index in range(num_orbitals - 2, -1, -1):
        parent, child = edges[index]
        theta[:, index] = np.arctan2(u[:, child], u[:, parent])
        u[:, parent] = np.hypot(u[:, parent], u[:, child])
        u[:, child] = 0.0
    return np.mod(theta / np.pi, 2.0)


def edge_amplitudes_squared(theta_over_pi: npt.ArrayLike, tree_edges: npt.ArrayLike) -> np.ndarray:
    """a_t^2 per row and edge: the squared norm of du/dtheta_t (theory.md 5.2).

    Rounding sensitivity: E||du||^2 = (Delta^2 / 12) * sum_t a_t^2.
    """
    angles = np.pi * np.asarray(theta_over_pi, dtype=np.float64)
    edges = np.asarray(tree_edges, dtype=np.int64)
    rows, num_angles = angles.shape
    v = np.zeros((rows, num_angles + 1))
    v[:, 0] = 1.0
    a2 = np.empty((rows, num_angles))
    for t, (p, q) in enumerate(edges):
        a2[:, t] = v[:, p] ** 2
        v[:, q] = np.sin(angles[:, t]) * v[:, p]
        v[:, p] = np.cos(angles[:, t]) * v[:, p]
    return a2


# ---------------------------------------------------------------------------
# Words
# ---------------------------------------------------------------------------


def angles_to_words(theta_over_pi: npt.ArrayLike, brot: int) -> npt.NDArray[np.int64]:
    """Nearest rounding of theta/pi (mod 2) to brot-bit words."""
    scaled = np.mod(np.asarray(theta_over_pi, dtype=np.float64), 2.0) * (1 << (brot - 1))
    return np.floor(scaled + 0.5).astype(np.int64) % (1 << brot)


def words_to_vectors(angle_words: npt.ArrayLike, tree_edges: npt.ArrayLike, brot: int) -> np.ndarray:
    """Decode words exactly as the verifier does."""
    words = np.asarray(angle_words)
    return dm.reconstruct_u_vectors(words / (1 << (brot - 1)), tree_edges)


def decoded_x(two_body_vectors: np.ndarray, w: np.ndarray) -> np.ndarray:
    """X^(rho c) from decoded vectors, lower-triangle symmetrized like the verifier."""
    X = dm.reconstruct_x(two_body_vectors, w)
    return np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)


def h1_prime(inputs, X: np.ndarray) -> np.ndarray:
    """h' = H1_THC - (eta/2) S + beta_1 I - sum W X, with H1_THC as the verifier builds it."""
    ref = inputs.ref
    h1_thc = np.asarray(ref["oei"]) - 0.5 * np.einsum("prrq->pq", ref["tei"])
    return dm.build_h1_prime(h1_thc, inputs.S, inputs.beta_1, ref["electrons"], inputs.W, X)


def encode_words(inputs, tree_edges: npt.ArrayLike, brot: int) -> npt.NDArray[np.int64]:
    """The starter pipeline: round two-body rows, then encode the eigenvectors of h'(decoded X).

    Returns the ``(N + R*B, N - 1)`` table, one-body rows first.
    """
    U = np.asarray(inputs.params["U"], dtype=np.float64)
    rank_r, bases_b, n = U.shape
    edges = check_tree(tree_edges, n)
    two_body = angles_to_words(tree_angles(U.reshape(-1, n), edges), brot)
    V = words_to_vectors(two_body, edges, brot).reshape(rank_r, bases_b, n)
    _, eigvecs = np.linalg.eigh(h1_prime(inputs, decoded_x(V, inputs.w)))
    one_body = angles_to_words(tree_angles(eigvecs.T, edges), brot)
    return np.vstack([one_body, two_body])


def exact_vectors(inputs) -> np.ndarray:
    """Unquantized ``(N + R*B, N)`` rows: eigenvectors of h'(exact X), then normalized U."""
    U = np.asarray(inputs.params["U"], dtype=np.float64)
    rank_r, bases_b, n = U.shape
    U = U / np.linalg.norm(U, axis=2, keepdims=True)
    _, eigvecs = np.linalg.eigh(h1_prime(inputs, decoded_x(U, inputs.w)))
    return np.vstack([eigvecs.T, U.reshape(rank_r * bases_b, n)])
