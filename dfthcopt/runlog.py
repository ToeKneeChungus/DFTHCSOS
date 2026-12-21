"""Append-only experiment log (``runs/log.jsonl``) and a leaderboard view.

One JSON object per line. ``kind`` is ``"proxy"`` (local model) or
``"official"`` (kickmix verifier). Each record keeps the factorization file's
SHA-256 so a result can be traced to the exact bytes it scored.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import uuid
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from dfthcopt.paths import RUN_LOG


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if math.isfinite(value) else str(value)  # "inf" / "nan"
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    return value


def record(
    result: dict[str, Any],
    *,
    kind: str,
    label: str = "",
    factorization: str | Path | None = None,
    notes: str = "",
    extra: dict[str, Any] | None = None,
    log_path: Path = RUN_LOG,
) -> dict[str, Any]:
    """Append one result to the log and return the stored entry."""
    entry: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "kind": kind,
        "label": label,
        "notes": notes,
    }
    if factorization is not None and Path(factorization).is_file():
        entry["factorization"] = {"path": str(Path(factorization).resolve()),
                                  "sha256": file_sha256(factorization)}
    entry["status"] = "PASS" if math.isfinite(float(result.get("score", math.inf))) else "REJECT"
    entry.update(result)
    if extra:
        entry["extra"] = extra
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(_jsonable(entry)) + "\n")
    return entry


def read(log_path: Path = RUN_LOG) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    with open(log_path, encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _score(entry: dict[str, Any]) -> float:
    try:
        return float(entry.get("score", "inf"))
    except (TypeError, ValueError):
        return math.inf


def leaderboard(entries: Iterable[dict[str, Any]], top: int = 20, kind: str | None = None) -> str:
    """Plain-text table, best score first (rejected entries last)."""
    rows = [e for e in entries if kind is None or e.get("kind") == kind]
    rows.sort(key=_score)
    header = (f"{'id':12} {'kind':8} {'status':6} {'score':>12} {'lam_eff':>8} {'T':>7} {'Q':>5} "
              f"{'shape':>12} {'b':>3} {'J':>3} {'e1':>6} {'e2':>6} {'gap+':>6}  label")
    lines = [header, "-" * len(header)]
    for e in rows[:top]:
        m = e.get("metrics", {})
        r = e.get("resources", {})
        shape = "x".join(str(x) for x in e.get("shape", [])) or "?"
        score = _score(e)
        gap = m.get("E_gap")
        lines.append(
            f"{e.get('id', ''):12} {e.get('kind', ''):8} {e.get('status', ''):6} "
            f"{score:>12.4e} {m.get('lambda_eff', float('nan')):>8.3f} "
            f"{r.get('toffoli', 0):>7.0f} {r.get('qubits', 0):>5} {shape:>12} "
            f"{e.get('brot', ''):>3} {e.get('batch_size', ''):>3} "
            f"{1e3 * m.get('error_1', float('nan')):>6.2f} {1e3 * m.get('error_2', float('nan')):>6.2f} "
            f"{(1e3 * (gap - 3.914898)) if isinstance(gap, (int, float)) else float('nan'):>6.1f}  "
            f"{e.get('label', '')}"
        )
    return "\n".join(lines)
