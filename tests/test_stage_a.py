"""Stage A engine: exact error_2 and gradients, Givens backprop, Table I/O, cuts, repairs."""

import numpy as np
import pytest

from dfthcopt import costs, givens as gv, stage_a as sa, twobody as tb
from dfthcopt.paths import SAMPLE_SUBMISSION_DIR, import_verifier
from dfthcopt.refcache import load_inputs_cached

NPZ = SAMPLE_SUBMISSION_DIR / "submission.npz"
N = 76


@pytest.fixture(scope="module")
def base():
    inputs = load_inputs_cached(NPZ)
    target = tb.TwoBodyTarget.from_inputs(inputs)
    table = sa.Table.load(NPZ, inputs)
    return inputs, target, table


@pytest.fixture(scope="module")
def small(base):
    """A cheap sub-table (first 3 ranks, 15 bases, 12 columns) for gradient and repair tests."""
    _, target, table = base
    R, B, C = 3, 15, 12
    words2 = table.two_body_words()[:R, :B]
    t = sa._with_two_body(table, words2, table.w[:R, :B, :C].copy(), table.W[:R, :C].copy())
    return target, t


def test_tei_pair_symmetry(base):
    tei = np.asarray(base[0].ref["tei"])
    assert np.array_equal(tei, tei.transpose(1, 0, 2, 3)) and np.array_equal(tei, tei.transpose(0, 1, 3, 2))


def test_decode_matches_verifier(base):
    import_verifier()
    from dfthcsos.scoreinfra import dfthc_math as dm
    _, _, table = base
    ref = dm.reconstruct_u_vectors(table.words / (1 << (table.brot - 1)), table.edges)
    assert np.array_equal(gv.decode_words(table.words, table.edges, table.brot), ref)


def test_error2_matches_verifier(base):
    inputs, target, table = base
    verify = import_verifier()
    exact = verify.evaluate_words(inputs, table.words, table.edges, table.brot)["error_2"]
    assert table.brot == 12
    assert abs(sa.error2(table, target) - exact) <= 1e-9 * exact


def _directional(f, x, d, h):
    return (f(x + h * d) - f(x - h * d)) / (2 * h)


def test_gradient_w_and_theta(small):
    target, t = small
    rng = np.random.default_rng(1)
    u2 = t.u2()
    ev = tb.evaluate(u2, t.w, target)
    d = rng.standard_normal(t.w.shape)
    fd = _directional(lambda w: tb.evaluate(u2, w, target, want_w=False, want_u=False).E, t.w, d, 1e-5)
    assert np.isclose(fd, np.sum(ev.grad_w * d), rtol=1e-5)
    R, B, _ = t.shape
    theta = gv.word_angles(t.words[N:], t.brot)
    g = gv.angle_gradient(theta, t.edges, ev.grad_u.reshape(R * B, N))
    d = rng.standard_normal(theta.shape)
    f = lambda th: tb.evaluate(gv.decode(th, t.edges).reshape(R, B, N), t.w, target,
                               want_w=False, want_u=False).E
    assert np.isclose(_directional(f, theta, d, 1e-6), np.sum(g * d), rtol=1e-5)


def test_table_roundtrip(base, tmp_path):
    inputs, target, table = base
    path = table.save(tmp_path / "t.npz")
    again = sa.Table.load(path)
    assert np.array_equal(again.words, table.words) and again.brot == table.brot
    assert np.allclose(again.w, table.w) and np.allclose(again.W, table.W, atol=1e-12)


@pytest.mark.parametrize("key,delta", [("C", (0, 0, -1)), ("R", (-1, 0, 0)), ("B", (0, -1, 0))])
def test_cuts_shrink_shape(small, key, delta):
    target, t = small
    out, info = sa.CUTS[key](t.copy(), target)
    assert out.shape == tuple(a + b for a, b in zip(t.shape, delta))
    assert out.num_vectors == N + out.shape[0] * out.shape[1]
    assert np.isclose(sa.error2(out, target), info["error_2"])


def test_cut_precision(small):
    target, t = small
    out, _ = sa.CUTS["b"](t.copy(), target)
    assert out.brot == t.brot - 1 and out.words.max() < (1 << out.brot)


def test_repair_never_increases(small):
    target, t = small
    t = t.copy()
    before = sa.error2(t, target)
    sa.repair(t, target, cycles=2, w_iter=20, word_rounds=10, log=lambda *_: None)
    assert sa.error2(t, target) <= before


def test_synth_model_reproduces_public_point():
    m = costs.synth_score((9, 127, 45), 7, 46.86210716348545)["J5"]
    assert m["Q"] == 405 and abs(m["T"] - 12862) < 5
