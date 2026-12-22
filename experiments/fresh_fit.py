"""Fresh fits from the rank-bound eigenmatrices at several shapes (theory.md Section 16.3).

Usage: python experiments/fresh_fit.py --shapes 9x127x45,9x95x45 --iters 2000 [--grouping consecutive]
Saves runs/experiments/fresh_<shape>_<grouping>.{npz,json}.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfthcopt import continuous, encode, fresh, twobody as tb  # noqa: E402
from dfthcopt.paths import SAMPLE_SUBMISSION_DIR  # noqa: E402
from dfthcopt.refcache import load_inputs_cached  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="9x127x45")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--grouping", default="consecutive")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    inputs = load_inputs_cached(SAMPLE_SUBMISSION_DIR / "submission.npz")
    target = tb.TwoBodyTarget.from_inputs(inputs)
    edges = encode.log_depth_tree_edges(76)
    for shape in a.shapes.split(","):
        R, B, C = (int(x) for x in shape.split("x"))
        t0 = time.time()
        u2, w = fresh.df_init(target, R, B, C, grouping=a.grouping, seed=a.seed)
        e0 = tb.error2(u2, w, target)
        print(f"{shape} ({a.grouping}): init error_2 {e0*1e3:.3f} mHa [{time.time()-t0:.0f}s]", flush=True)
        res = continuous.fit(continuous.theta_from_vectors(u2, edges), w, edges, target, a.iters,
                             log=lambda s: print(s, flush=True))
        print(f"{shape}: final {res['error_2']*1e3:.4f} mHa ({res['message']}) [{time.time()-t0:.0f}s]", flush=True)
        out = Path(f"runs/experiments/fresh_{shape}_{a.grouping}_s{a.seed}")
        np.savez(out.with_suffix(".npz"), theta=res["theta"], w=res["w"], edges=edges)
        out.with_suffix(".json").write_text(json.dumps({"shape": [R, B, C], "init_mHa": e0 * 1e3,
            "final_mHa": res["error_2"] * 1e3, "trace": res["trace"], "message": res["message"],
            "seconds": time.time() - t0}, indent=1))


if __name__ == "__main__":
    main()
