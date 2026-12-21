"""Project paths and the import shim for the competition verifier.

The verifier package ``verifiers/dfthcsos`` imports ``kickmix`` at module load,
but ``kickmix/kickmix.so`` is a Linux x86-64 build. On other platforms this
module installs a stub ``kickmix`` so the verifier's *metric* and *cost* code
(numpy/scipy only) can be imported unchanged. Anything that actually needs the
simulator raises ``KickmixUnavailable``; use ``dfthcopt.official`` for that.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERIFIERS_DIR = PROJECT_ROOT / "verifiers"
VERIFIER_PACKAGE_DIR = VERIFIERS_DIR / "dfthcsos"
KICKMIX_DIR = PROJECT_ROOT / "kickmix"
SAMPLE_SUBMISSION_DIR = PROJECT_ROOT / "sample_submission" / "dfthcsos"
CACHE_DIR = PROJECT_ROOT / "cache"
RUNS_DIR = PROJECT_ROOT / "runs"
RUN_LOG = RUNS_DIR / "log.jsonl"
DOCKER_DIR = PROJECT_ROOT / "docker"


class KickmixUnavailable(RuntimeError):
    """Raised when simulator functionality is used where kickmix cannot load."""


def _install_kickmix_stub() -> None:
    stub = types.ModuleType("kickmix")
    stub.__dict__["__dfthcopt_stub__"] = True

    def __getattr__(name: str):  # noqa: N807 (module-level __getattr__)
        raise KickmixUnavailable(
            f"kickmix.{name} is unavailable here (kickmix.so is Linux x86-64 only); "
            "run the official verifier with `python -m dfthcopt verify` (Docker)"
        )

    stub.__getattr__ = __getattr__  # type: ignore[attr-defined]
    sys.modules["kickmix"] = stub


def _ensure_paths() -> None:
    for path in (str(VERIFIERS_DIR), str(KICKMIX_DIR)):
        if path not in sys.path:
            sys.path.insert(0, path)


def have_kickmix() -> bool:
    """True if the real kickmix extension imports on this machine."""
    _ensure_paths()
    module = sys.modules.get("kickmix")
    if module is not None:
        return not getattr(module, "__dfthcopt_stub__", False)
    try:
        import kickmix  # noqa: F401
    except ImportError:
        return False
    return True


def import_verifier():
    """Import and return ``dfthcsos.verify`` (with a kickmix stub if needed)."""
    if not have_kickmix():
        _install_kickmix_stub()
    import dfthcsos.verify as verify

    return verify
