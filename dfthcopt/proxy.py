"""Fast local proxy for the competition score (no kickmix needed).

Metrics come from the verifier's own ``evaluate_words``. Resources come from
``dfthcopt.costs`` (exact for reference-QROM circuits). The score and the
rejection reasons come from the verifier's ``score_from_metrics`` and
``rejection_reason``. Every result also carries:

* ``margins``: distance to each acceptance gate (positive = inside);
* ``decomposition``: the exact lambda_eff identity of theory.md Prop. 3,
  ``lambda_eff^2 = E_gap * (|c0| + 2P + 2 sigma)``, and the floor ``sqrt(F |c0|)``.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from dfthcopt import costs, encode
from dfthcopt.paths import import_verifier
from dfthcopt.refcache import load_inputs_cached

verify = import_verifier()
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402

ERROR_THRESHOLD = verify.ERROR_2_THRESHOLD
E_GAP_FLOOR = verify.E_GAP_FLOOR


def lambda_decomposition(inputs, angle_words: npt.ArrayLike | None, tree_edges, brot: int | None) -> dict:
    """Terms of lambda_eff^2 = E_gap (|c0| + 2P + 2 sigma) for decoded (or exact) vectors."""
    ref = inputs.ref
    rank_r, bases_b, _ = inputs.w.shape
    n = int(ref["orbitals"])
    if angle_words is None:
        U = np.asarray(inputs.params["U"], dtype=np.float64)
        V = U / np.linalg.norm(U, axis=2, keepdims=True)
    else:
        rows = encode.words_to_vectors(np.asarray(angle_words)[n:], tree_edges, brot)
        V = (rows / np.linalg.norm(rows, axis=1, keepdims=True)).reshape(rank_r, bases_b, n)
    eigenvalues = np.linalg.eigvalsh(encode.h1_prime(inputs, encode.decoded_x(V, inputs.w)))
    c0 = inputs.energy_upper - ref["ecore"] + ref["electrons"] * inputs.beta_1
    P = float(np.sum(np.clip(eigenvalues, 0, None)))
    Nneg = float(np.sum(np.clip(-eigenvalues, 0, None)))
    quarter_W2 = 0.25 * float(np.sum(inputs.W ** 2))
    sigma = dm.lambda_h2(inputs.w, inputs.W) - quarter_W2
    w = inputs.w
    mixed = np.mean(np.any(w > 0, axis=1) & np.any(w < 0, axis=1))
    e_gap = c0 + 2 * Nneg + 2 * quarter_W2
    return {
        "c0": float(c0),
        "P": P,
        "N_neg": Nneg,
        "half_W2": 2 * quarter_W2,
        "sigma": float(sigma),
        "mixed_sign_fraction": float(mixed),
        "E_gap_identity": float(e_gap),
        "lambda_eff_identity": float(np.sqrt(e_gap * (abs(c0) + 2 * P + 2 * sigma))),
        "lambda_eff_floor": float(np.sqrt(E_GAP_FLOOR * abs(c0))),
    }


def margins(metrics: Mapping[str, Any]) -> dict:
    return {
        "error_1_mHa": 1e3 * (verify.ERROR_1_THRESHOLD - metrics["error_1"]),
        "error_2_mHa": 1e3 * (verify.ERROR_2_THRESHOLD - metrics["error_2"]),
        "E_gap_mHa": 1e3 * (metrics["E_gap"] - E_GAP_FLOOR),
        "Lambda": metrics["Lambda"] - verify.LAMBDA_FLOOR,
    }


def _resolve_tree(tree: str | npt.ArrayLike, n: int) -> tuple[str, np.ndarray]:
    if isinstance(tree, str):
        if tree not in encode.TREES:
            raise ValueError(f"unknown tree {tree!r}; choose from {sorted(encode.TREES)}")
        return tree, encode.TREES[tree](n)
    return "custom", encode.check_tree(tree, n)


def score_words(
    inputs,
    angle_words: npt.ArrayLike,
    tree_edges: npt.ArrayLike,
    brot: int,
    batch_size: int | None = None,
    *,
    angles: str = "reference",
    decompose: bool = True,
) -> dict[str, Any]:
    """Proxy-score a word table for already loaded inputs.

    ``angles``: ``"reference"`` counts the reference QROM on these words
    (exact early exits); ``"dense"`` assumes A - 2 Toffolis per circuit.
    """
    t0 = time.perf_counter()
    words = np.asarray(angle_words, dtype=np.int64)
    num_vectors = words.shape[0]
    J = batch_size or costs.max_batch_size(num_vectors, brot)
    if J < 1:
        raise ValueError(f"no batch size fits the {verify.QUBIT_CAP}-qubit cap at brot={brot}")
    metrics = verify.evaluate_words(inputs, words, tree_edges, brot)
    t1 = time.perf_counter()
    if angles == "reference":
        angle_costs = costs.angles_costs_reference(words, brot, J)
    elif angles == "dense":
        angle_costs = costs.angles_costs_dense(num_vectors, brot, J)
    else:
        raise ValueError("angles must be 'reference' or 'dense'")
    resources = costs.resource_costs(inputs.w.shape, brot, angle_costs)
    result = {
        "shape": [int(x) for x in inputs.w.shape],
        "num_vectors": int(num_vectors),
        "brot": int(brot),
        "batch_size": int(J),
        "num_circuits": costs.num_batches(J),
        "angles_model": angles,
        "metrics": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in metrics.items()},
        "resources": resources,
        "angles_per_circuit_toffoli": angle_costs["per_circuit_toffoli"],
        "score": float(verify.score_from_metrics(metrics, resources)),
        "rejection_reason": verify.rejection_reason(metrics, resources),
        "margins": margins(metrics),
    }
    if decompose:
        result["decomposition"] = lambda_decomposition(inputs, words, tree_edges, brot)
    result["seconds"] = {"metrics": t1 - t0, "total": time.perf_counter() - t0}
    return result


def score_factorization(
    factorization: str | Path | Mapping[str, npt.ArrayLike],
    brot: int | None = None,
    *,
    tree: str | npt.ArrayLike = "auto",
    batch_size: int | None = None,
    angle_words: npt.ArrayLike | None = None,
    reencode: bool = False,
    angles: str = "reference",
) -> dict[str, Any]:
    """Proxy-score a factorization ``.npz`` (or mapping).

    Tree: ``"auto"`` uses the npz's ``tree_edges`` if present, else log-depth;
    or pass ``"log_depth"``, ``"path"``, ``"from_npz"`` or an edge array.

    Words: explicit ``angle_words``; else the npz's ``angle_words`` when the
    tree is the npz's own and ``reencode`` is false; else nearest-rounding
    encoding of ``U`` at ``brot`` (required then). When stored words are used
    without ``brot``, it is inferred as the bit length of the largest word
    (``brot_inferred`` is set in the result).
    """
    inputs = load_inputs_cached(factorization)
    n = inputs.num_orbitals
    npz: dict[str, np.ndarray] = {}
    if isinstance(factorization, (str, Path)):
        with np.load(factorization, allow_pickle=False) as archive:
            npz = {k: np.array(archive[k]) for k in archive.files if k in ("angle_words", "tree_edges")}
    elif isinstance(factorization, Mapping):
        npz = {k: np.asarray(factorization[k]) for k in ("angle_words", "tree_edges") if k in factorization}

    if isinstance(tree, str) and tree in ("auto", "from_npz"):
        if "tree_edges" in npz:
            tree_name, edges = "from_npz", encode.check_tree(npz["tree_edges"], n)
        elif tree == "from_npz":
            raise ValueError("tree='from_npz' but the factorization has no tree_edges")
        else:
            tree_name, edges = _resolve_tree("log_depth", n)
    else:
        tree_name, edges = _resolve_tree(tree, n)

    source, inferred = "given", False
    if angle_words is None and not reencode and tree_name == "from_npz" and "angle_words" in npz:
        angle_words, source = npz["angle_words"], "npz"
        if brot is None:
            brot, inferred = max(1, int(np.max(angle_words)).bit_length()), True
    if brot is None:
        raise ValueError("brot is required unless stored angle_words are used")
    if angle_words is None:
        angle_words, source = encode.encode_words(inputs, edges, brot), "nearest"
    result = score_words(inputs, angle_words, edges, brot, batch_size, angles=angles)
    result.update(tree=tree_name, words_source=source, brot_inferred=inferred)
    return result


def exact_metrics(factorization: str | Path | Mapping[str, npt.ArrayLike]) -> dict[str, Any]:
    """Unquantized metrics (one-body rows = exact eigenvectors): the fit quality alone."""
    inputs = load_inputs_cached(factorization)
    metrics = dm.evaluate_dfthc_vectors(
        encode.exact_vectors(inputs), inputs.w, inputs.W, inputs.S, inputs.beta_1,
        inputs.ref, energy_upper=inputs.energy_upper,
    )
    return {
        "shape": [int(x) for x in inputs.w.shape],
        "metrics": {k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in metrics.items()},
        "margins": margins(metrics),
        "decomposition": lambda_decomposition(inputs, None, None, None),
    }
