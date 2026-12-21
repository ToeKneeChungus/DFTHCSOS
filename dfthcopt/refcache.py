"""Cached reference integrals and verifier-identical ``SubmissionInputs``.

``dfthcsos.verify.load_inputs`` re-parses the 128 MB FCIDUMP on every call
(about 7-10 s). Here the parsed reference is cached once under ``cache/`` as
``.npy`` files, keyed by the FCIDUMP's SHA-256, and kept in memory per process.

Exactness: the verifier's ``tei`` is a float64 array holding float32-rounded
values, so it is stored as float32 and widened back losslessly; ``oei`` and
``h1_thc`` are stored as float64. ``tests/test_infra.py`` checks that the
cached reference equals a fresh parse bit for bit.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from dfthcopt.paths import CACHE_DIR, import_verifier

_MEMORY: dict[str, dict[str, Any]] = {}


def _reference_module():
    import_verifier()
    from dfthcsos.scoreinfra import reference

    return reference


def cache_directory() -> Path:
    reference = _reference_module()
    return CACHE_DIR / f"reference_{reference.SYSTEM}_{reference.FCIDUMP_SHA256[:16]}"


def build_reference_cache(force: bool = False) -> Path:
    """Parse the packaged FCIDUMP with the verifier's reader and cache it."""
    reference = _reference_module()
    directory = cache_directory()
    meta_path = directory / "meta.json"
    if meta_path.is_file() and not force:
        return directory
    ref = reference.load_reference(reference.check_fcidump())
    tei32 = ref["tei"].astype(np.float32)
    if not np.array_equal(tei32.astype(np.float64), ref["tei"]):
        raise AssertionError("tei is not exactly float32-representable; cannot cache losslessly")
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "oei.npy", ref["oei"])
    np.save(directory / "tei_f32.npy", tei32)
    np.save(directory / "h1_thc.npy", ref["h1_thc"])
    meta = {
        "system": reference.SYSTEM,
        "fcidump_sha256": reference.FCIDUMP_SHA256,
        "orbitals": int(ref["orbitals"]),
        "electrons": int(ref["electrons"]),
        "ecore": float(ref["ecore"]),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return directory


def load_reference_cached() -> dict[str, Any]:
    """The verifier's ``load_reference(...)`` dict, from cache (built on first use)."""
    directory = build_reference_cache()
    key = str(directory)
    if key not in _MEMORY:
        meta = json.loads((directory / "meta.json").read_text())
        _MEMORY[key] = {
            "orbitals": meta["orbitals"],
            "electrons": meta["electrons"],
            "ecore": meta["ecore"],
            "oei": np.load(directory / "oei.npy"),
            "tei": np.load(directory / "tei_f32.npy").astype(np.float64),
            "h1_thc": np.load(directory / "h1_thc.npy"),
        }
    return _MEMORY[key]


def load_inputs_cached(
    factorization: str | Path | Mapping[str, npt.ArrayLike],
):
    """Exactly ``dfthcsos.verify.load_inputs`` but with the cached reference.

    Mirrors the verifier: validates the factorization, replaces ``H1_I`` and
    ``Hsym_lower`` by the fixed baseline shift, and converts to native
    ``(w, W, S, beta_1)``.
    """
    verify = import_verifier()
    reference = _reference_module()
    params = reference.load_factorization(factorization)
    if np.shape(params["U"])[-1] != reference.ORBITALS:
        raise ValueError(
            f"factorization has {np.shape(params['U'])[-1]} orbitals, "
            f"{reference.SYSTEM} has {reference.ORBITALS}"
        )
    params.update(reference.load_fixed_shifts())
    w, W, S, beta_1 = verify.native_inputs(params)
    return verify.SubmissionInputs(
        factorization_file=None if isinstance(factorization, Mapping) else Path(factorization),
        params=params,
        ref=load_reference_cached(),
        w=w,
        W=W,
        S=S,
        beta_1=beta_1,
        energy_upper=reference.UPPER_ENERGY,
    )
