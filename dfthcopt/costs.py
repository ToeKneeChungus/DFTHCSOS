"""Resource model: exact for reference-QROM ANGLE circuits (theory.md Sections 6-7).

* ``reference_qrom_toffolis`` mirrors the recursion of
  ``verifiers/dfthcsos/example_submission/angle_k_reference_circuit.py`` and
  counts its ``init_and`` calls: the circuit's Toffoli-like gates. None are
  measurement-conditioned, so the simulator's mean count equals this.
* ``resource_costs`` composes ANGLES and heuristic costs exactly like
  ``dfthcsos.verify.resource_costs`` and returns a dict with the same keys, so
  the verifier's ``score_from_metrics`` / ``rejection_reason`` apply unchanged.
"""

from __future__ import annotations

from math import ceil

import numpy as np
import numpy.typing as npt

from dfthcopt.paths import import_verifier

verify = import_verifier()

NUM_ORBITALS = 76


def selection_bits(num_vectors: int) -> int:
    return (int(num_vectors) - 1).bit_length()


def num_batches(batch_size: int, num_angles: int = NUM_ORBITALS - 1) -> int:
    return max(1, ceil(num_angles / batch_size))


def reference_qrom_qubits(num_vectors: int, brot: int, batch_size: int) -> int:
    """selection + J*brot word qubits + (n_sel - 1) AND ladder."""
    n = selection_bits(num_vectors)
    return n + batch_size * brot + (n - 1 if n > 1 else 0)


def max_batch_size(num_vectors: int, brot: int, cap: int = verify.QUBIT_CAP) -> int:
    """Largest J whose reference QROM fits the qubit cap (0 if none)."""
    n = selection_bits(num_vectors)
    return max(0, (cap - n - (n - 1 if n > 1 else 0)) // brot)


def batch_deltas(angle_words: npt.ArrayLike, batch_size: int) -> np.ndarray:
    """``(K, A, J)``: delta[0] = batch[0], delta[k] = batch[k] XOR batch[k-1]."""
    words = np.asarray(angle_words, dtype=np.int64)
    num_vectors, num_angles = words.shape
    k = num_batches(batch_size, num_angles)
    padded = np.zeros((num_vectors, k * batch_size), dtype=np.int64)
    padded[:, :num_angles] = words
    batches = padded.reshape(num_vectors, k, batch_size).transpose(1, 0, 2)
    deltas = batches.copy()
    deltas[1:] ^= batches[:-1]
    return deltas


def reference_qrom_toffolis(delta: npt.ArrayLike) -> int:
    """Toffolis of the reference QROM for one ``(A, J)`` delta table.

    Each split below the top level costs one ``init_and``. A node entirely
    inside [0, A) whose entries all equal one scalar (or that holds a single
    address) is loaded without splitting, exactly as the reference builder does.
    """
    delta = np.asarray(delta, dtype=np.int64)
    num_rows = delta.shape[0]
    if num_rows < 2:
        raise ValueError("need at least 2 addresses")
    # Per-row scalar-constant flag and value, to test blocks without rescanning.
    row_const = np.all(delta == delta[:, :1], axis=1)
    row_value = delta[:, 0]
    num_bits = (num_rows - 1).bit_length()

    def block_constant(lo: int, hi: int) -> bool:
        return bool(row_const[lo:hi].all() and np.all(row_value[lo:hi] == row_value[lo]))

    def node(lo: int, hi: int) -> int:
        if lo >= num_rows:
            return 0
        if hi <= num_rows and (hi - lo == 1 or block_constant(lo, hi)):
            return 0
        mid = (lo + hi) // 2
        if num_rows <= mid:
            return node(lo, mid)
        return 1 + node(lo, mid) + node(mid, hi)

    half = 1 << (num_bits - 1)
    return node(0, half) + node(half, 2 * half)


def angles_costs_reference(angle_words: npt.ArrayLike, brot: int, batch_size: int) -> dict:
    """ANGLES costs of the reference construction, keyed like ``verify.angles_costs``."""
    words = np.asarray(angle_words, dtype=np.int64)
    num_vectors = words.shape[0]
    per_circuit = [reference_qrom_toffolis(d) for d in batch_deltas(words, batch_size)]
    toffoli = 2 * sum(per_circuit)  # forward + reverse traversal
    qubits = reference_qrom_qubits(num_vectors, brot, batch_size)
    n_sel = selection_bits(num_vectors)
    persistent = batch_size * brot
    return {
        "toffoli_per_pass": toffoli / 2,
        "toffoli": toffoli,
        "qubits": qubits,
        "selection_qubits": n_sel,
        "persistent_qubits": persistent,
        "temporary_qubits": qubits - n_sel - persistent,
        "per_circuit_toffoli": per_circuit,
    }


def angles_costs_dense(num_vectors: int, brot: int, batch_size: int) -> dict:
    """ANGLES costs assuming no early exits (generic data): T_k = A - 2."""
    n_sel = selection_bits(num_vectors)
    k = num_batches(batch_size)
    toffoli = 2 * k * (num_vectors - 2)
    qubits = reference_qrom_qubits(num_vectors, brot, batch_size)
    persistent = batch_size * brot
    return {
        "toffoli_per_pass": toffoli / 2,
        "toffoli": toffoli,
        "qubits": qubits,
        "selection_qubits": n_sel,
        "persistent_qubits": persistent,
        "temporary_qubits": qubits - n_sel - persistent,
        "per_circuit_toffoli": [num_vectors - 2] * k,
    }


SYNTH_CONSTANT = 1.039  # [M] calibrated: public loaders, 3220 per pass at A=1219, b=7, J=5


def angles_costs_synth(num_vectors: int, brot: int, batch_size: int,
                       constant: float = SYNTH_CONSTANT) -> dict:
    """[M] Synthesized loaders: T_k ~ constant * sqrt(J*b*A) per loader per pass (theory.md 6.4, 12.3).

    The loader temps are assumed to fill the 128-qubit cap (an upper bound on what
    a synthesizer may use); they matter only if they exceed the heuristic temps.
    """
    n_sel = selection_bits(num_vectors)
    k = num_batches(batch_size)
    per = constant * (batch_size * brot * num_vectors) ** 0.5
    persistent = batch_size * brot
    qubits = verify.QUBIT_CAP
    return {
        "toffoli_per_pass": k * per,
        "toffoli": 2 * k * per,
        "qubits": qubits,
        "selection_qubits": n_sel,
        "persistent_qubits": persistent,
        "temporary_qubits": max(0, qubits - n_sel - persistent),
        "per_circuit_toffoli": [per] * k,
    }


def synth_score(shape: tuple[int, int, int], brot: int, lambda_eff: float,
                batch_size: int | None = None, constant: float = SYNTH_CONSTANT) -> dict:
    """[M] Model score lambda_eff * T * Q with synthesized loaders.

    With ``batch_size=None`` it reports both J=5 (the public choice) and the best J under the cap.
    """
    R, B, C = shape
    A = NUM_ORBITALS + R * B
    n_sel = selection_bits(A)
    J_max = max(1, (verify.QUBIT_CAP - n_sel) // brot)
    out = {}
    for label, Js in (("J5", [batch_size or 5]), ("Jbest", range(1, J_max + 1))):
        best = None
        for J in Js:
            if n_sel + J * brot > verify.QUBIT_CAP:
                continue
            r = resource_costs(shape, brot, angles_costs_synth(A, brot, J, constant))
            score = lambda_eff * r["toffoli"] * r["qubits"]
            if best is None or score < best["score"]:
                best = {"J": J, "score": score, "T": r["toffoli"], "Q": r["qubits"]}
        out[label] = best
    return out


def resource_costs(shape: tuple[int, int, int], brot: int, angles: dict,
                   num_orbitals: int = NUM_ORBITALS) -> dict:
    """``verify.resource_costs`` with ANGLES costs supplied instead of simulated."""
    rank_r, bases_b, ensemble_c = shape
    heuristic = verify.heuristic_costs(num_orbitals, rank_r, bases_b, ensemble_c, brot)
    persistent = heuristic["persistent_qubits"] + angles["persistent_qubits"]
    temporary = max(heuristic["temporary_qubits"], angles["temporary_qubits"])
    return {
        "brot": int(brot),
        "keep_bits": verify.KEEP_BITS,
        "angles_toffoli_per_pass": angles["toffoli_per_pass"],
        "angles_toffoli": angles["toffoli"],
        "angles_qubits": angles["qubits"],
        "angles_selection_qubits": angles["selection_qubits"],
        "angles_persistent_qubits": angles["persistent_qubits"],
        "angles_temporary_qubits": angles["temporary_qubits"],
        **{k: v for k, v in heuristic.items() if k.startswith(("outer", "inner", "givens"))},
        "heuristic_persistent_qubits": heuristic["persistent_qubits"],
        "heuristic_temporary_qubits": heuristic["temporary_qubits"],
        "heuristic_toffoli": heuristic["toffoli"],
        "heuristic_qubits": heuristic["qubits"],
        "persistent_qubits": persistent,
        "temporary_qubits": temporary,
        "toffoli": angles["toffoli"] + heuristic["toffoli"],
        "qubits": persistent + temporary,
        "angles_within_cap": angles["qubits"] <= verify.QUBIT_CAP,
    }


def shape_costs(rank_r: int, bases_b: int, ensemble_c: int, brot: int,
                batch_size: int | None = None) -> dict:
    """Data-independent costs of a shape (dense ANGLES, J = max under the cap by default)."""
    num_vectors = NUM_ORBITALS + rank_r * bases_b
    J = batch_size or max_batch_size(num_vectors, brot)
    if J < 1:
        raise ValueError(f"no batch size fits the qubit cap at brot={brot}")
    resources = resource_costs(
        (rank_r, bases_b, ensemble_c), brot, angles_costs_dense(num_vectors, brot, J)
    )
    resources.update(batch_size=J, num_circuits=num_batches(J), num_vectors=num_vectors,
                     toffoli_x_qubits=resources["toffoli"] * resources["qubits"])
    return resources
