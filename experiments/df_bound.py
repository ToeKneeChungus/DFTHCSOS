"""Rank bound on error_2 (theory.md Section 16.1).

G = sum_(rho c) x x^T (packed, scaled) is PSD with rank <= R*C, so for any shape
    error_2 >= eps_DF(RC) = sqrt( sum_{i > RC, l_i > 0} l_i^2 + sum_{l_i < 0} l_i^2 ),
with l_i the eigenvalues of the packed target Tt sorted in decreasing order.
Writes runs/experiments/df_bound.json and the eigenpairs to cache/df_eig.npz (for fresh fits).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfthcopt import twobody as tb  # noqa: E402
from dfthcopt.paths import CACHE_DIR, SAMPLE_SUBMISSION_DIR  # noqa: E402
from dfthcopt.refcache import load_inputs_cached  # noqa: E402


def main():
    t0 = time.time()
    inputs = load_inputs_cached(SAMPLE_SUBMISSION_DIR / "submission.npz")  # only S (fixed shift) and tei are used
    target = tb.TwoBodyTarget.from_inputs(inputs)
    lam, vec = np.linalg.eigh(target.Tt)
    order = np.argsort(-lam)
    lam, vec = lam[order], vec[:, order]
    neg2 = float(np.sum(lam[lam < 0] ** 2))
    pos = lam[lam > 0]
    tail = np.concatenate([np.cumsum((pos ** 2)[::-1])[::-1], [0.0]])  # tail[k] = sum_{i>=k} pos_i^2
    ks = [50, 100, 150, 200, 250, 300, 350, 400, 405, 450, 500, 600, 700, 800, 1000, 1500]
    bound = {k: float(np.sqrt(tail[min(k, len(pos))] + neg2)) for k in ks}
    res = {"num_positive": int(pos.size), "num_negative": int((lam < 0).sum()),
           "negative_part_mHa": float(np.sqrt(neg2) * 1e3), "bound_mHa": {k: v * 1e3 for k, v in bound.items()},
           "min_rank_for_20mHa": int(np.argmax(np.sqrt(tail + neg2) <= 0.02)) if np.any(np.sqrt(tail + neg2) <= 0.02) else None,
           "top_eigs": lam[:10].tolist(), "seconds": time.time() - t0}
    print(json.dumps(res, indent=1))
    out = Path("runs/experiments/df_bound.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    np.savez(CACHE_DIR / "df_eig.npz", lam=lam[:2000], vec=vec[:, :2000])


if __name__ == "__main__":
    main()
