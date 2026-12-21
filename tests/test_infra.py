"""Infrastructure tests: the proxy must agree with the verifier and with theory.

Run: .venv/bin/python -m pytest tests -q
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from dfthcopt import costs, encode, proxy, runlog
from dfthcopt.paths import SAMPLE_SUBMISSION_DIR, have_kickmix, import_verifier
from dfthcopt.refcache import load_inputs_cached, load_reference_cached

verify = import_verifier()
BASELINE = SAMPLE_SUBMISSION_DIR / "submission.npz"
# Published in verifiers/dfthcsos/SCORING_README.md.
BASELINE_SCORE = 3355599588.3155365
BASELINE_LAMBDA_EFF = 49.30136925057438


@pytest.fixture(scope="module")
def baseline_result():
    return proxy.score_factorization(BASELINE)


# --- reference cache -----------------------------------------------------------------


def test_cached_reference_is_bit_identical_to_fresh_parse():
    from dfthcsos.scoreinfra import reference

    fresh = reference.load_reference(reference.check_fcidump())
    cached = load_reference_cached()
    for key in ("orbitals", "electrons", "ecore"):
        assert cached[key] == fresh[key]
    for key in ("oei", "tei", "h1_thc"):
        assert cached[key].dtype == fresh[key].dtype
        assert np.array_equal(cached[key], fresh[key]), key


def test_cached_inputs_match_verifier_load_inputs():
    a = verify.load_inputs(BASELINE)
    b = load_inputs_cached(BASELINE)
    assert np.array_equal(a.w, b.w) and np.array_equal(a.W, b.W)
    assert np.array_equal(a.S, b.S) and a.beta_1 == b.beta_1 and a.energy_upper == b.energy_upper


# --- proxy score vs published baseline ------------------------------------------------


def test_baseline_score_matches_published(baseline_result):
    r = baseline_result
    assert r["words_source"] == "npz" and r["brot"] == 12 and r["batch_size"] == 8
    assert r["resources"]["toffoli"] == 93237
    assert r["resources"]["qubits"] == 730
    assert r["resources"]["angles_qubits"] == 119
    assert r["angles_per_circuit_toffoli"] == [3974] * 10
    assert math.isclose(r["metrics"]["lambda_eff"], BASELINE_LAMBDA_EFF, rel_tol=1e-12)
    assert math.isclose(r["score"], BASELINE_SCORE, rel_tol=1e-12)
    assert r["rejection_reason"] is None


def test_reencoding_baseline_reproduces_stored_words():
    inputs = load_inputs_cached(BASELINE)
    with np.load(BASELINE) as z:
        stored, edges = z["angle_words"], z["tree_edges"]
    assert np.array_equal(edges, encode.log_depth_tree_edges(76))
    words = encode.encode_words(inputs, edges, 12)
    assert np.array_equal(words[76:], stored[76:])  # two-body rows: plain nearest rounding


def test_dense_shape_costs_match_baseline():
    r = costs.shape_costs(65, 60, 60, 12)
    assert (r["toffoli"], r["qubits"], r["heuristic_toffoli"]) == (93237, 730, 13757)
    assert (r["batch_size"], r["num_circuits"]) == (8, 10)


# --- theory checks --------------------------------------------------------------------


def test_lambda_identity_prop3(baseline_result):
    d, m = baseline_result["decomposition"], baseline_result["metrics"]
    assert math.isclose(d["E_gap_identity"], m["E_gap"], rel_tol=1e-9)
    assert math.isclose(d["lambda_eff_identity"], m["lambda_eff"], rel_tol=1e-9)
    assert d["sigma"] >= 0 and d["lambda_eff_floor"] < m["lambda_eff"]
    assert math.isclose(d["lambda_eff_floor"], 46.786, abs_tol=1e-3)


@pytest.mark.parametrize("tree", ["log_depth", "path"])
def test_tree_roundtrip_and_orthogonal_coordinates(tree):
    rng = np.random.default_rng(1)
    n = 12
    edges = encode.TREES[tree](n)
    u = rng.normal(size=(3, n))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    theta = encode.tree_angles(u, edges)
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors

    assert np.allclose(reconstruct_u_vectors(theta, edges), u, atol=1e-12)
    a2 = encode.edge_amplitudes_squared(theta, edges)
    h = 1e-7
    base = reconstruct_u_vectors(theta[:1], edges)[0]
    jac = np.stack([
        (reconstruct_u_vectors(theta[:1] + h * np.eye(n - 1)[t], edges)[0] - base) / (h * np.pi)
        for t in range(n - 1)
    ], axis=1)
    gram = jac.T @ jac
    assert np.allclose(np.diag(gram), a2[0], atol=1e-5)
    assert np.abs(gram - np.diag(np.diag(gram))).max() < 1e-5


# --- QROM Toffoli counter -------------------------------------------------------------


@pytest.mark.parametrize("num_rows", [2, 3, 5, 64, 100, 257, 1000])
def test_qrom_dense_count_is_A_minus_2(num_rows):
    rng = np.random.default_rng(num_rows)
    delta = rng.integers(1, 4096, size=(num_rows, 3))
    assert costs.reference_qrom_toffolis(delta) == num_rows - 2


def test_qrom_constant_aligned_block_saves_size_minus_one():
    rng = np.random.default_rng(0)
    delta = rng.integers(1, 4096, size=(64, 2))
    delta[16:32] = 0  # aligned dyadic block of 16 equal scalars
    assert costs.reference_qrom_toffolis(delta) == 62 - 15
    delta[16:32, 1] = 7  # rows identical but not one scalar: the reference does not exit early
    assert costs.reference_qrom_toffolis(delta) == 62


def test_cap_table():
    assert costs.max_batch_size(3976, 12) == 8
    assert costs.max_batch_size(3976, 13) == 8
    assert costs.max_batch_size(3976, 10) == 10
    assert costs.max_batch_size(1000, 12) == 9


# --- run log --------------------------------------------------------------------------


def test_runlog_roundtrip(tmp_path, baseline_result):
    log = tmp_path / "log.jsonl"
    runlog.record(baseline_result, kind="proxy", label="t", factorization=BASELINE, log_path=log)
    entries = runlog.read(log)
    assert entries[0]["status"] == "PASS" and len(entries[0]["factorization"]["sha256"]) == 64
    json.dumps(entries)
    assert "t" in runlog.leaderboard(entries)


# --- official verifier ----------------------------------------------------------------


def _docker_ok() -> bool:
    try:
        from dfthcopt.official import _docker

        _docker()
        return True
    except Exception:
        return False


@pytest.mark.slow
@pytest.mark.skipif(not (have_kickmix() or _docker_ok()), reason="needs kickmix or a running Docker daemon")
def test_official_verifier_on_baseline():
    from dfthcopt import official

    out = official.verify(SAMPLE_SUBMISSION_DIR)
    assert out["status"] == "PASS"
    assert math.isclose(out["score"], BASELINE_SCORE, rel_tol=1e-9)
