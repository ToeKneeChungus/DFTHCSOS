"""Is a 6-bit table plausible? (theory.md Section 15)

1. Relax the public table's two-body angles to continuous theta and jointly fit (theta, w)
   by L-BFGS on error_2^2: the continuous floor eps_cont at 9x127x45.
2. Round that optimum to b = 8, 7, 6 (nearest) and refit w only: eps_round(b).
3. b = 6 quantization-aware anneal: minimize E + mu * sum sin^2(pi * theta / LSB) with mu
   increasing, then round and refit w: eps_qat(6).
4. One-body rows: error_1 of the exact h1' eigenvectors rounded at b = 8, 7, 6.

Usage: python experiments/b6_plausibility.py NPZ [--iters 300]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfthcopt import encode, givens as gv, stage_a as sa, twobody as tb  # noqa: E402
from dfthcopt.paths import import_verifier  # noqa: E402
from dfthcopt.refcache import load_inputs_cached  # noqa: E402

import_verifier()
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402

N = 76


def joint_fit(theta, w, edges, target, iters, mu=0.0, lsb=None, log=None):
    R, B, C = w.shape
    nt = theta.size

    def fg(x):
        th = x[:nt].reshape(theta.shape)
        ww = x[nt:].reshape(w.shape)
        u2 = gv.decode(th, edges).reshape(R, B, N)
        ev = tb.evaluate(u2, ww, target)
        gth = gv.angle_gradient(th, edges, ev.grad_u.reshape(R * B, N))
        f = ev.E
        if mu:
            phase = np.pi * th / lsb
            f += mu * np.sum(np.sin(phase) ** 2)
            gth = gth + mu * (np.pi / lsb) * np.sin(2 * phase)
        return f, np.concatenate([gth.ravel(), ev.grad_w.ravel()])

    res = minimize(fg, np.concatenate([theta.ravel(), w.ravel()]), jac=True, method="L-BFGS-B",
                   options={"maxiter": iters, "maxcor": 30, "ftol": 1e-16, "gtol": 1e-14})
    return res.x[:nt].reshape(theta.shape), res.x[nt:].reshape(w.shape), int(res.nit)


def round_and_refit(theta, w, table, target, brot, w_iter=200):
    lsb = np.pi / (1 << (brot - 1))
    words2 = np.mod(np.rint(theta / lsb).astype(np.int64), 1 << brot)
    t = sa.Table(np.concatenate([table.words[:N] * 0, words2]), table.edges, brot, w.copy(), table.W, table.extra)
    raw = sa.error2(t, target)
    sa.refit_w(t, target, maxiter=w_iter)
    return raw, sa.error2(t, target), t


def error1_at(inputs, table, brot):
    """error_1 when the one-body rows are the exact h1' eigenvectors rounded at brot."""
    u2 = table.u2()
    X = dm.reconstruct_x(u2, table.w)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    h1_thc = np.asarray(inputs.ref["oei"]) - 0.5 * np.einsum("prrq->pq", np.asarray(inputs.ref["tei"]))
    hp = dm.build_h1_prime(h1_thc, inputs.S, inputs.beta_1, inputs.ref["electrons"], table.W, X)
    _, vecs = np.linalg.eigh(hp)
    out = {}
    for b in brot:
        th = encode.tree_angles(vecs.T, table.edges)
        words = np.mod(np.rint(th * (1 << (b - 1))).astype(np.int64), 1 << b)
        v = gv.decode_words(words, table.edges, b)
        out[b] = dm.h1_thc_reconstruction_error(v, h1_thc, inputs.S, inputs.beta_1, inputs.ref["electrons"], table.W, X)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--iters", type=int, default=300)
    args = ap.parse_args()
    t0 = time.time()
    inputs = load_inputs_cached(args.npz)
    target = tb.TwoBodyTarget.from_inputs(inputs)
    table = sa.Table.load(args.npz, inputs)
    res = {"shape": table.shape, "start_error_2": sa.error2(table, target)}
    print(f"start: error_2 {res['start_error_2']*1e3:.4f} mHa at b{table.brot}", flush=True)

    res["error_1_rounded_eigvecs_public_X"] = error1_at(inputs, table, [8, 7, 6])
    print("error_1 (exact h1' eigenvectors, nearest rounding):",
          {b: f"{v*1e3:.2f} mHa" for b, v in res["error_1_rounded_eigvecs_public_X"].items()}, flush=True)

    theta0 = gv.word_angles(table.words[N:], table.brot)
    th, w, nit = joint_fit(theta0, table.w.copy(), table.edges, target, args.iters)
    u2 = gv.decode(th, table.edges).reshape(table.shape[0], table.shape[1], N)
    res["eps_cont"] = tb.error2(u2, w, target)
    print(f"continuous floor (theta, w joint, {nit} it): {res['eps_cont']*1e3:.4f} mHa  [{time.time()-t0:.0f}s]", flush=True)

    res["round"] = {}
    for b in (8, 7, 6):
        raw, fixed, _ = round_and_refit(th, w, table, target, b)
        res["round"][b] = {"raw": raw, "w_refit": fixed}
        print(f"  nearest-round to b{b}: raw {raw*1e3:.3f} mHa, after w refit {fixed*1e3:.3f} mHa", flush=True)

    lsb6 = np.pi / 32
    E_ref = res["eps_cont"] ** 2
    thq, wq = th.copy(), w.copy()
    res["qat6"] = []
    for k, mu_rel in enumerate([1e-4, 1e-3, 1e-2, 1e-1]):
        mu = mu_rel * E_ref / thq.size
        thq, wq, nit = joint_fit(thq, wq, table.edges, target, args.iters // 2, mu=mu, lsb=lsb6)
        frac = np.abs(np.mod(thq / lsb6 + 0.5, 1.0) - 0.5)
        raw, fixed, t6 = round_and_refit(thq, wq, table, target, 6)
        res["qat6"].append({"mu_rel": mu_rel, "mean_offgrid": float(frac.mean()), "raw": raw, "w_refit": fixed})
        print(f"  QAT b6 stage {k} (mu_rel {mu_rel:g}): mean off-grid {frac.mean():.3f} LSB, "
              f"round {raw*1e3:.3f} -> w refit {fixed*1e3:.3f} mHa  [{time.time()-t0:.0f}s]", flush=True)
    best = min(r["w_refit"] for r in res["qat6"])
    res["seconds"] = time.time() - t0
    out = Path("runs/experiments/b6_plausibility.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"best b6 error_2 {best*1e3:.3f} mHa; wrote {out}  [{res['seconds']:.0f}s]")


if __name__ == "__main__":
    main()
