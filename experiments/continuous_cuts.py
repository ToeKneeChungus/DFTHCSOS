"""Continuous frontier around the public table (theory.md Section 16.4).

1. Resume the continuous (theta, w) state from continuous_floor.py and fit --extra more iterations.
2. From that optimum apply single cuts (off-grid, so no quantization in the way):
     C-k  drop the k columns whose (sequential) removal raises error_2 least
     B-k  per rank, drop k bases (greedy, exact error_2)
     R-1  drop the rank whose removal raises error_2 least
   then refit --cut-iters iterations. Report the continuous floor per shape.
Usage: python experiments/continuous_cuts.py runs/experiments/continuous_public.npz --extra 6000 --cut-iters 3000 --cuts C1,C3,C5,B8,R1
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfthcopt import continuous, givens as gv, twobody as tb  # noqa: E402
from dfthcopt.paths import SAMPLE_SUBMISSION_DIR  # noqa: E402
from dfthcopt.refcache import load_inputs_cached  # noqa: E402

N = 76


def u2_of(theta, edges, R, B):
    return gv.decode(theta, edges).reshape(R, B, N)


def cut(theta, w, edges, target, kind, k):
    R, B, C = w.shape
    u2 = u2_of(theta, edges, R, B)
    th = theta.reshape(R, B, N - 1)
    if kind == "C":
        for _ in range(k):
            errs = [tb.error2(u2, np.delete(w, c, axis=2), target) for c in range(w.shape[2])]
            w = np.delete(w, int(np.argmin(errs)), axis=2)
        return theta, w
    if kind == "R":
        errs = [tb.error2(np.delete(u2, r, 0), np.delete(w, r, 0), target) for r in range(R)]
        r = int(np.argmin(errs))
        return np.delete(th, r, 0).reshape(-1, N - 1), np.delete(w, r, 0)
    if kind == "B":
        keep = np.ones((R, B), bool)
        w = w.copy()
        for _ in range(k):
            ev = tb.evaluate(u2, w, target, want_u=False)
            score = -np.sum(w * ev.grad_w, axis=2)
            score[~keep] = np.inf
            for r in range(R):
                best, best_e = None, np.inf
                for b in np.argsort(score[r])[:6]:
                    if not keep[r, b]:
                        continue
                    wt = w.copy()
                    wt[r, b] = 0.0
                    e = tb.error2(u2, wt, target)
                    if e < best_e:
                        best, best_e = b, e
                w[r, best] = 0.0
                keep[r, best] = False
        Bn = B - k
        return th[keep].reshape(R * Bn, N - 1), w[keep].reshape(R, Bn, C)
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("state")
    ap.add_argument("--extra", type=int, default=6000)
    ap.add_argument("--cut-iters", type=int, default=3000)
    ap.add_argument("--cuts", default="C1,C3,C5,B8,R1")
    a = ap.parse_args()
    t0 = time.time()
    target = tb.TwoBodyTarget.from_inputs(load_inputs_cached(SAMPLE_SUBMISSION_DIR / "submission.npz"))
    z = np.load(a.state)
    theta, w, edges = z["theta"], z["w"], z["edges"]
    R, B, C = w.shape
    print(f"resume {R}x{B}x{C}: {tb.error2(u2_of(theta, edges, R, B), w, target)*1e3:.4f} mHa", flush=True)
    log = lambda s: print(s, flush=True)
    res = continuous.fit(theta, w, edges, target, a.extra, every=1000, log=log)
    theta, w = res["theta"], res["w"]
    out = {"base": {"shape": [R, B, C], "mHa": res["error_2"] * 1e3, "trace": res["trace"]}, "cuts": {}}
    np.savez("runs/experiments/continuous_public_long.npz", theta=theta, w=w, edges=edges)
    print(f"base {R}x{B}x{C}: {res['error_2']*1e3:.4f} mHa after +{a.extra} [{time.time()-t0:.0f}s]", flush=True)
    for spec in a.cuts.split(","):
        kind, k = spec[0], int(spec[1:])
        th2, w2 = cut(theta, w, edges, target, kind, k)
        R2, B2, C2 = w2.shape
        raw = tb.error2(u2_of(th2, edges, R2, B2), w2, target)
        r2 = continuous.fit(th2, w2, edges, target, a.cut_iters, every=1000, log=log)
        out["cuts"][spec] = {"shape": [R2, B2, C2], "raw_mHa": raw * 1e3, "mHa": r2["error_2"] * 1e3, "trace": r2["trace"]}
        np.savez(f"runs/experiments/continuous_cut_{spec}.npz", theta=r2["theta"], w=r2["w"], edges=edges)
        print(f"cut {spec} -> {R2}x{B2}x{C2}: raw {raw*1e3:.3f} -> {r2['error_2']*1e3:.4f} mHa [{time.time()-t0:.0f}s]", flush=True)
        Path("runs/experiments/continuous_cuts.json").write_text(json.dumps(out, indent=1))
    print(f"done [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
