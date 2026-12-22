"""Follow-up to b6_plausibility.py (theory.md Section 15).

A. Rounding-noise law: from the continuous optimum, perturb every two-body angle by
   uniform noise of width one LSB (the statistics of naive rounding of a generic
   continuous solution) at b = 8, 7, 6, refit w, and record error_2 (2 seeds each).
   This calibrates how much on-grid optimization gains over naive rounding
   (the public table: 20 mHa on the b7 grid).
B. Strong quantization-aware anneal at b = 6: mu_rel in 1, 10, 100, 1000 (penalty
   comparable to and then dominating E), then round and refit w.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from b6_plausibility import joint_fit, round_and_refit  # noqa: E402
from dfthcopt import givens as gv, stage_a as sa, twobody as tb  # noqa: E402
from dfthcopt.refcache import load_inputs_cached  # noqa: E402

N = 76


def main():
    npz = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    t0 = time.time()
    inputs = load_inputs_cached(npz)
    target = tb.TwoBodyTarget.from_inputs(inputs)
    table = sa.Table.load(npz, inputs)
    R, B, C = table.shape
    th, w, _ = joint_fit(gv.word_angles(table.words[N:], table.brot), table.w.copy(), table.edges, target, iters)
    eps_cont = tb.error2(gv.decode(th, table.edges).reshape(R, B, N), w, target)
    print(f"continuous floor {eps_cont*1e3:.4f} mHa [{time.time()-t0:.0f}s]", flush=True)
    res = {"eps_cont": eps_cont, "noise": {}, "qat6": []}

    for b in (9, 8, 7, 6):
        lsb = np.pi / (1 << (b - 1))
        vals = []
        for seed in (0, 1):
            rng = np.random.default_rng(seed)
            thn = th + rng.uniform(-lsb / 2, lsb / 2, th.shape)
            t = sa.Table(table.words.copy(), table.edges, table.brot, w.copy(), table.W, table.extra)
            u2 = gv.decode(thn, table.edges).reshape(R, B, N)
            raw = tb.error2(u2, w, target)
            from scipy.optimize import minimize

            def fg(x):
                ev = tb.evaluate(u2, x.reshape(w.shape), target, want_u=False)
                return ev.E, ev.grad_w.ravel()
            r = minimize(fg, w.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 200, "ftol": 1e-16, "gtol": 1e-14})
            vals.append((raw, float(np.sqrt(r.fun))))
        res["noise"][b] = vals
        print(f"  uniform 1-LSB noise at b{b}: raw {np.mean([v[0] for v in vals])*1e3:.2f} mHa, "
              f"after w refit {np.mean([v[1] for v in vals])*1e3:.2f} mHa  [{time.time()-t0:.0f}s]", flush=True)

    lsb6 = np.pi / 32
    E_ref = eps_cont ** 2
    thq, wq = th.copy(), w.copy()
    for mu_rel in (1, 10, 100, 1000):
        mu = mu_rel * E_ref / thq.size
        thq, wq, _ = joint_fit(thq, wq, table.edges, target, iters // 2, mu=mu, lsb=lsb6)
        frac = np.abs(np.mod(thq / lsb6 + 0.5, 1.0) - 0.5)
        cont = tb.error2(gv.decode(thq, table.edges).reshape(R, B, N), wq, target)
        raw, fixed, _ = round_and_refit(thq, wq, table, target, 6)
        res["qat6"].append({"mu_rel": mu_rel, "mean_offgrid": float(frac.mean()), "cont": cont, "raw": raw, "w_refit": fixed})
        print(f"  QAT b6 mu_rel {mu_rel:g}: off-grid {frac.mean():.3f} LSB, continuous {cont*1e3:.2f}, "
              f"rounded {raw*1e3:.2f} -> w refit {fixed*1e3:.2f} mHa  [{time.time()-t0:.0f}s]", flush=True)
    out = Path("runs/experiments/b6_calibrate.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {out} [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
