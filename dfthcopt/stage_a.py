"""Stage A: the feasibility frontier (theory.md Sections 13.2 and 14).

A ``Table`` is a factorization whose two-body vectors *are* their angle words on
the b-bit grid. Repairs lower error_2 at a fixed shape: L-BFGS on the continuous
weights ``w`` and greedy batched +-1 LSB descent on the words, accepted only on an
exact decrease. Cuts shrink the shape by one unit of B, R, C or b, choosing what
to remove by exact error_2. ``W`` (the native R x C scalars) is held fixed: it
does not enter error_2 (Prop. 4) and is re-fitted for lambda in Stage B.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from dfthcopt import givens as gv
from dfthcopt import twobody as tb
from dfthcopt.costs import NUM_ORBITALS as N


@dataclass
class Table:
    words: np.ndarray        # (N + R*B, N-1) int64: one-body rows then (rho, b) rows
    edges: np.ndarray        # (N-1, 2)
    brot: int
    w: np.ndarray            # (R, B, C) float64
    W: np.ndarray            # (R, C) native scalars (fixed in Stage A)
    extra: dict = field(default_factory=dict)   # H1_I, Hsym_lower (replaced by the verifier anyway)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(x) for x in self.w.shape)

    @property
    def num_vectors(self) -> int:
        return self.words.shape[0]

    def two_body_words(self) -> np.ndarray:
        R, B, _ = self.shape
        return self.words[N:].reshape(R, B, N - 1)

    def u2(self) -> np.ndarray:
        R, B, _ = self.shape
        return gv.decode_words(self.words[N:], self.edges, self.brot).reshape(R, B, N)

    def copy(self) -> "Table":
        return replace(self, words=self.words.copy(), w=self.w.copy(), W=self.W.copy(), extra=dict(self.extra))

    # ---- npz in/out (the verifier's factorization layout) ----
    @classmethod
    def load(cls, path: str | Path, inputs=None) -> "Table":
        from dfthcopt.refcache import load_inputs_cached
        inputs = inputs or load_inputs_cached(path)
        z = np.load(path, allow_pickle=False)
        words = z["angle_words"].astype(np.int64)
        brot = int(words.max()).bit_length() if "brot" not in z.files else int(z["brot"])
        return cls(words=words, edges=z["tree_edges"].astype(np.int64), brot=max(brot, 1),
                   w=inputs.w.copy(), W=inputs.W.copy(),
                   extra={"H1_I": z["H1_I"], "Hsym_lower": z["Hsym_lower"]})

    def arrays(self) -> dict[str, np.ndarray]:
        return {
            "U": self.u2(),
            "W": self.w,
            "H2_I": self.W + self.w.sum(axis=1),
            "H1_I": np.asarray(self.extra["H1_I"]),
            "Hsym_lower": np.asarray(self.extra["Hsym_lower"]),
            "angle_words": self.words.astype(np.int64),
            "tree_edges": self.edges,
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.arrays())
        return path


def error2(table: Table, target: tb.TwoBodyTarget) -> float:
    return tb.error2(table.u2(), table.w, target)


# ---------------------------------------------------------------------------
# Repairs
# ---------------------------------------------------------------------------


def refit_w(table: Table, target: tb.TwoBodyTarget, *, maxiter: int = 100) -> dict:
    """L-BFGS on w at fixed words. Returns {error_2 before, after, iterations}."""
    u2 = table.u2()
    shape = table.w.shape
    before = tb.error2(u2, table.w, target)

    def fg(x):
        ev = tb.evaluate(u2, x.reshape(shape), target, want_w=True, want_u=False)
        return ev.E, ev.grad_w.ravel()

    res = minimize(fg, table.w.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxcor": 20, "ftol": 1e-15, "gtol": 1e-14})
    if res.fun < before ** 2:
        table.w = res.x.reshape(shape)
    return {"before": before, "after": tb.error2(u2, table.w, target), "iterations": int(res.nit)}


def word_gradient(table: Table, target: tb.TwoBodyTarget) -> tuple[float, np.ndarray]:
    """(E, dE/dtheta) for the two-body rows, theta in radians, shape (R*B, N-1)."""
    R, B, C = table.shape
    theta = gv.word_angles(table.words[N:], table.brot)
    u2 = gv.decode(theta, table.edges).reshape(R, B, N)
    ev = tb.evaluate(u2, table.w, target, want_w=False, want_u=True)
    return ev.E, gv.angle_gradient(theta, table.edges, ev.grad_u.reshape(R * B, N))


def word_descent(table: Table, target: tb.TwoBodyTarget, *, rounds: int = 200,
                 batch: int | None = None, seconds: float = 600.0) -> dict:
    """Greedy batched +-1 LSB moves, at most one per row per round.

    Each round ranks rows by the first-order gain |dE/dtheta| * LSB of their best
    angle, applies the top ``batch`` moves, and keeps them only if the exact E
    drops (the batch grows by 1.5x on success and halves on failure).
    """
    R, B, _ = table.shape
    lsb = np.pi / (1 << (table.brot - 1))
    period = 1 << table.brot
    rows_total = R * B
    batch = batch or max(1, rows_total // 8)
    E, g = word_gradient(table, target)
    start_error = float(np.sqrt(E))
    accepted = tried = 0
    t0 = time.time()
    for _ in range(rounds):
        if time.time() - t0 > seconds or batch < 1:
            break
        best_t = np.argmax(np.abs(g), axis=1)
        gain = np.abs(g[np.arange(rows_total), best_t]) * lsb
        order = np.argsort(-gain)[:batch]
        order = order[gain[order] > 0]
        if order.size == 0:
            break
        step = -np.sign(g[order, best_t[order]]).astype(np.int64)
        trial = table.words.copy()
        rr = N + order
        trial[rr, best_t[order]] = np.mod(trial[rr, best_t[order]] + step, period)
        cand = replace(table, words=trial)
        tried += 1
        E_new = error2(cand, target) ** 2
        if E_new < E:
            table.words = trial
            accepted += 1
            batch = min(rows_total, int(np.ceil(batch * 1.5)))
            E, g = word_gradient(table, target)
        else:
            batch //= 2
    return {"before": start_error, "after": float(np.sqrt(E)), "rounds_tried": tried,
            "rounds_accepted": accepted, "seconds": time.time() - t0}


def repair(table: Table, target: tb.TwoBodyTarget, *, cycles: int = 6, tol: float = 1e-4,
           w_iter: int = 100, word_rounds: int = 200, seconds: float = 1800.0,
           log=print) -> dict:
    """Alternate refit_w and word_descent until the relative gain per cycle < tol."""
    t0 = time.time()
    history = [error2(table, target)]
    for cycle in range(cycles):
        a = refit_w(table, target, maxiter=w_iter)
        b = word_descent(table, target, rounds=word_rounds,
                         seconds=max(1.0, seconds - (time.time() - t0)))
        history.append(b["after"])
        log(f"  repair cycle {cycle}: w {a['before']*1e3:.4f} -> {a['after']*1e3:.4f} mHa "
            f"({a['iterations']} it), words -> {b['after']*1e3:.4f} mHa "
            f"({b['rounds_accepted']}/{b['rounds_tried']} batches, {b['seconds']:.0f}s)")
        if history[-2] - history[-1] < tol * history[-2] or time.time() - t0 > seconds:
            break
    return {"history": history, "seconds": time.time() - t0}


# ---------------------------------------------------------------------------
# Cuts (each returns a new Table one unit smaller)
# ---------------------------------------------------------------------------


def _with_two_body(table: Table, two_body_words: np.ndarray, w: np.ndarray, W: np.ndarray) -> Table:
    R, B, _ = w.shape
    words = np.concatenate([table.words[:N], two_body_words.reshape(R * B, N - 1)])
    return replace(table, words=words, w=w, W=W)


def cut_column(table: Table, target: tb.TwoBodyTarget) -> tuple[Table, dict]:
    """C -> C-1: drop the weight column c (all ranks) whose removal raises error_2 least."""
    u2 = table.u2()
    trials = [tb.error2(u2, np.delete(table.w, c, axis=2), target) for c in range(table.shape[2])]
    c = int(np.argmin(trials))
    return (_with_two_body(table, table.two_body_words(), np.delete(table.w, c, axis=2),
                           np.delete(table.W, c, axis=1)), {"removed_column": c, "error_2": trials[c]})


def cut_rank(table: Table, target: tb.TwoBodyTarget) -> tuple[Table, dict]:
    """R -> R-1: drop the rank rho (its B vectors and C columns) whose removal raises error_2 least."""
    u2 = table.u2()
    trials = [tb.error2(np.delete(u2, r, axis=0), np.delete(table.w, r, axis=0), target)
              for r in range(table.shape[0])]
    r = int(np.argmin(trials))
    return (_with_two_body(table, np.delete(table.two_body_words(), r, axis=0),
                           np.delete(table.w, r, axis=0), np.delete(table.W, r, axis=0)),
            {"removed_rank": r, "error_2": trials[r]})


def cut_basis(table: Table, target: tb.TwoBodyTarget, *, shortlist: int = 6) -> tuple[Table, dict]:
    """B -> B-1: remove one basis vector from every rank, greedily rank by rank.

    Candidates per rank are shortlisted by the first-order change -sum_c w dE/dw,
    then chosen by exact error_2 with the earlier ranks' removals already applied.
    """
    R, B, C = table.shape
    u2 = table.u2()
    ev = tb.evaluate(u2, table.w, target, want_w=True, want_u=False)
    first_order = -np.sum(table.w * ev.grad_w, axis=2)              # (R, B)
    w = table.w.copy()
    removed = []
    for r in range(R):
        cands = np.argsort(first_order[r])[:shortlist]
        best, best_err = None, np.inf
        for b in cands:
            w_try = w.copy()
            w_try[r, b, :] = 0.0
            err = tb.error2(u2, w_try, target)
            if err < best_err:
                best, best_err = int(b), err
        w[r, best, :] = 0.0
        removed.append(best)
    keep = np.ones((R, B), bool)
    keep[np.arange(R), removed] = False
    words2 = table.two_body_words()[keep].reshape(R, B - 1, N - 1)
    w2 = w[keep].reshape(R, B - 1, C)
    return _with_two_body(table, words2, w2, table.W.copy()), {"removed_bases": removed, "error_2": best_err}


def cut_precision(table: Table, target: tb.TwoBodyTarget) -> tuple[Table, dict]:
    """b -> b-1: halve every word (nearest, ties to even), one-body rows included."""
    if table.brot <= 2:
        raise ValueError("brot is already minimal")
    period = 1 << (table.brot - 1)
    words = np.mod(np.rint(table.words / 2.0).astype(np.int64), period)
    out = replace(table, words=words, brot=table.brot - 1)
    return out, {"error_2": error2(out, target)}


CUTS = {"C": cut_column, "R": cut_rank, "B": cut_basis, "b": cut_precision}
