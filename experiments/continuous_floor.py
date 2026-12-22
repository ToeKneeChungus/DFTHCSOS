"""Continuous floor at a fixed shape (theory.md Section 16.2).

Joint L-BFGS over (theta, w) on error_2^2, angles off-grid, from a table's start.
Logs error_2 every --every iterations and saves the final continuous state to
runs/experiments/continuous_<label>.npz (theta, w).

Usage: python experiments/continuous_floor.py NPZ --iters 3000 --label public
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfthcopt import givens as gv, stage_a as sa, twobody as tb  # noqa: E402
from dfthcopt.refcache import load_inputs_cached  # noqa: E402

N = 76


def fit(theta, w, edges, target, iters, every=250, log=print, t0=None):
    t0 = t0 or time.time()
    R, B, C = w.shape
    nt = theta.size
    trace = []
    state = {"n": 0}

    def fg(x):
        th = x[:nt].reshape(theta.shape)
        ev = tb.evaluate(gv.decode(th, edges).reshape(R, B, N), x[nt:].reshape(w.shape), target)
        gth = gv.angle_gradient(th, edges, ev.grad_u.reshape(R * B, N))
        return ev.E, np.concatenate([gth.ravel(), ev.grad_w.ravel()])

    def cb(xk):
        state["n"] += 1
        if state["n"] % every == 0:
            e = float(np.sqrt(fg(xk)[0]))
            trace.append((state["n"], e))
            log(f"  it {state['n']:5d}: error_2 {e*1e3:.4f} mHa  [{time.time()-t0:.0f}s]")

    res = minimize(fg, np.concatenate([theta.ravel(), w.ravel()]), jac=True, method="L-BFGS-B", callback=cb,
                   options={"maxiter": iters, "maxcor": 30, "ftol": 1e-16, "gtol": 1e-14})
    return res.x[:nt].reshape(theta.shape), res.x[nt:].reshape(w.shape), float(np.sqrt(res.fun)), trace, res.message


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--every", type=int, default=250)
    ap.add_argument("--label", default="run")
    a = ap.parse_args()
    t0 = time.time()
    inputs = load_inputs_cached(a.npz)
    target = tb.TwoBodyTarget.from_inputs(inputs)
    table = sa.Table.load(a.npz, inputs)
    print(f"start {table.shape} b{table.brot}: error_2 {sa.error2(table, target)*1e3:.4f} mHa", flush=True)
    th, w, e, trace, msg = fit(gv.word_angles(table.words[N:], table.brot), table.w.copy(), table.edges,
                               target, a.iters, a.every, t0=t0, log=lambda s: print(s, flush=True))
    print(f"final continuous error_2 {e*1e3:.4f} mHa ({msg})  [{time.time()-t0:.0f}s]")
    out = Path(f"runs/experiments/continuous_{a.label}")
    np.savez(out.with_suffix(".npz"), theta=th, w=w, edges=table.edges)
    out.with_suffix(".json").write_text(json.dumps({"shape": table.shape, "final_mHa": e * 1e3, "trace": trace,
                                                    "message": str(msg), "seconds": time.time() - t0}, indent=1))


if __name__ == "__main__":
    main()
