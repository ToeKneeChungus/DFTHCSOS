"""Frontier store and probes for Stage A (theory.md Sections 13.2 and 14).

Every evaluated table is saved as ``runs/frontier/<id>.npz`` and indexed in
``runs/frontier/index.jsonl`` with its shape, error_2, the verifier's full metrics
(error_1, lambda_eff, gates; exact, via ``evaluate_words``) and the [M] model score
with synthesized loaders at the public lambda_eff (Stage B is assumed to restore it).
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dfthcopt import costs, runlog
from dfthcopt import stage_a as sa
from dfthcopt import twobody as tb
from dfthcopt.paths import RUNS_DIR, import_verifier
from dfthcopt.refcache import load_inputs_cached

FRONTIER_DIR = RUNS_DIR / "frontier"
INDEX = FRONTIER_DIR / "index.jsonl"
PUBLIC_LAMBDA = 46.86210716348545   # public-best lambda_eff (theory.md 12.2)
ERROR_LIMIT = 0.02


def verifier_metrics(table: sa.Table) -> dict:
    verify = import_verifier()
    inputs = load_inputs_cached(table.arrays())
    return {k: (float(v) if not isinstance(v, bool) else v)
            for k, v in verify.evaluate_words(inputs, table.words, table.edges, table.brot).items()}


def record(table: sa.Table, *, op: str, parent: str | None, label: str = "", notes: str = "",
           info: dict | None = None, directory: Path = FRONTIER_DIR) -> dict:
    entry_id = uuid.uuid4().hex[:12]
    path = table.save(directory / f"{entry_id}.npz")
    metrics = verifier_metrics(table)
    model = costs.synth_score(table.shape, table.brot, PUBLIC_LAMBDA)
    entry = {
        "id": entry_id,
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parent": parent, "op": op, "label": label, "notes": notes,
        "shape": list(table.shape), "brot": table.brot, "A": table.num_vectors,
        "error_2": metrics["error_2"], "error_1": metrics["error_1"],
        "slack_2_mHa": (ERROR_LIMIT - metrics["error_2"]) * 1e3,
        "metrics": metrics,
        "model_at_public_lambda": model,
        "model_ratio_J5": model["J5"]["score"] / costs.synth_score((9, 127, 45), 7, PUBLIC_LAMBDA)["J5"]["score"],
        "npz": str(path), "npz_sha256": runlog.file_sha256(path),
        "info": runlog._jsonable(info or {}),
    }
    with open(directory / "index.jsonl", "a", encoding="utf-8") as stream:
        stream.write(json.dumps(runlog._jsonable(entry)) + "\n")
    return entry


def read(directory: Path = FRONTIER_DIR) -> list[dict]:
    path = directory / "index.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def fmt(entry: dict) -> str:
    R, B, C = entry["shape"]
    m = entry["model_at_public_lambda"]
    return (f"{entry['id']}  {entry['op']:<14s} {R:>2d}x{B:<3d}x{C:<3d} b{entry['brot']}  "
            f"err2 {entry['error_2']*1e3:8.4f} mHa (slack {entry['slack_2_mHa']:+8.4f})  "
            f"err1 {entry['error_1']*1e3:8.4f}  lam {entry['metrics']['lambda_eff']:.5f}  "
            f"model J5 x{entry['model_ratio_J5']:.3f}  (best J{m['Jbest']['J']}: {m['Jbest']['score']:.4e})")


def probe(npz: str | Path, *, cuts: str = "BRCb", repair_cycles: int = 4, seconds: float = 900.0,
          label: str = "", log=print) -> list[dict]:
    """The first Stage A experiment (theory.md 13.3, step 1).

    1. Record the table as given.
    2. Repair it at fixed shape: how much error_2 slack can w-refit + word descent buy?
    3. From the repaired table, apply each single cut, record it raw and after repair.
    """
    t0 = time.time()
    inputs = load_inputs_cached(npz)
    target = tb.TwoBodyTarget.from_inputs(inputs)
    base = sa.Table.load(npz, inputs)
    entries = [record(base, op="load", parent=None, label=label, notes=str(npz))]
    log(fmt(entries[-1]))

    fixed = base.copy()
    log("repair at fixed shape:")
    info = sa.repair(fixed, target, cycles=repair_cycles, seconds=seconds, log=log)
    entries.append(record(fixed, op="repair", parent=entries[0]["id"], label=label, info=info))
    log(fmt(entries[-1]))
    root = entries[-1]["id"]

    for key in cuts:
        cut_table, cut_info = sa.CUTS[key](fixed.copy(), target)
        entries.append(record(cut_table, op=f"cut_{key}", parent=root, label=label, info=cut_info))
        log(fmt(entries[-1]))
        cut_id = entries[-1]["id"]
        log(f"repair after cut {key}:")
        info = sa.repair(cut_table, target, cycles=repair_cycles, seconds=seconds, log=log)
        entries.append(record(cut_table, op=f"cut_{key}+repair", parent=cut_id, label=label, info=info))
        log(fmt(entries[-1]))
    log(f"probe done in {time.time() - t0:.0f}s")
    return entries
