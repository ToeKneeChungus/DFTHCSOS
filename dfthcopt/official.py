"""Run the official kickmix verifier (``verifiers/dfthcsos/verify.py``).

Natively when kickmix imports (Linux x86-64, Python 3.13); otherwise in the
``linux/amd64`` Docker image from ``docker/Dockerfile`` with ``verifiers/``,
``kickmix/`` and the submission directory mounted read-only. The verifier's
JSON output is returned unchanged, plus a ``runner`` field.

A submission directory holds ``angle_k_0.kmb|kmx ...`` and ``submission.npz``
(with ``tree_edges``), the layout the verifier reads by default.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from dfthcopt.paths import DOCKER_DIR, KICKMIX_DIR, VERIFIERS_DIR, have_kickmix

IMAGE = "dfthcopt-verify:py313"


class OfficialVerifyError(RuntimeError):
    pass


def _docker() -> str:
    exe = shutil.which("docker")
    if exe is None:
        raise OfficialVerifyError("docker not found on PATH")
    probe = subprocess.run([exe, "info", "--format", "{{.ServerVersion}}"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        raise OfficialVerifyError(
            "the Docker daemon is not reachable (start Docker Desktop): "
            + (probe.stderr.strip() or probe.stdout.strip())
        )
    return exe


def build_image(force: bool = False) -> None:
    exe = _docker()
    if not force:
        exists = subprocess.run([exe, "image", "inspect", IMAGE], capture_output=True)
        if exists.returncode == 0:
            return
    subprocess.run([exe, "build", "--platform", "linux/amd64", "-t", IMAGE, str(DOCKER_DIR)],
                   check=True)


def _verifier_args(salt: str, shots_per_address: int | None, seed: int | None) -> list[str]:
    args: list[str] = []
    if salt:
        args += ["--salt", salt]
    if shots_per_address is not None:
        args += ["--shots-per-address", str(shots_per_address)]
    if seed is not None:
        args += ["--seed", str(seed)]
    return args


def verify(
    run_dir: str | Path,
    *,
    salt: str = "",
    shots_per_address: int | None = None,
    seed: int | None = None,
    runner: str = "auto",
    timeout: float = 3600,
) -> dict[str, Any]:
    """Verify a submission directory; return the verifier's JSON (PASS or FAIL)."""
    run_dir = Path(run_dir).resolve()
    if not (run_dir / "submission.npz").is_file():
        raise FileNotFoundError(f"{run_dir} has no submission.npz")
    extra = _verifier_args(salt, shots_per_address, seed)
    if runner == "auto":
        runner = "native" if have_kickmix() else "docker"

    if runner == "native":
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(KICKMIX_DIR), str(VERIFIERS_DIR), env.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        cmd = [sys.executable, "dfthcsos/verify.py", str(run_dir), *extra]
        proc = subprocess.run(cmd, cwd=VERIFIERS_DIR, env=env, capture_output=True,
                              text=True, timeout=timeout)
    elif runner == "docker":
        exe = _docker()
        build_image()
        cmd = [
            exe, "run", "--rm", "--platform", "linux/amd64",
            "-v", f"{VERIFIERS_DIR}:/work/verifiers:ro",
            "-v", f"{KICKMIX_DIR}:/work/kickmix:ro",
            "-v", f"{run_dir}:/submission:ro",
            IMAGE, "python", "dfthcsos/verify.py", "/submission", *extra,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    else:
        raise ValueError("runner must be 'auto', 'native' or 'docker'")

    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError as error:
        raise OfficialVerifyError(
            f"verifier produced no JSON (exit {proc.returncode}).\n"
            f"stdout:\n{proc.stdout[-4000:]}\nstderr:\n{proc.stderr[-4000:]}"
        ) from error
    out["runner"] = runner
    return out


def to_log_result(out: dict[str, Any], run_dir: str | Path) -> dict[str, Any]:
    """Reshape the verifier's JSON into the run-log layout used by proxy results."""
    import numpy as np

    with np.load(Path(run_dir) / "submission.npz", allow_pickle=False) as archive:
        shape = [int(x) for x in archive["W"].shape]
    if out.get("status") != "PASS":
        return {"score": float("inf"), "shape": shape, "rejection_reason": out.get("error"),
                "runner": out.get("runner"), "run_dir": str(Path(run_dir).resolve())}
    return {
        "score": out["score"],
        "shape": shape,
        "num_vectors": None,
        "brot": out["brot"],
        "batch_size": out["batch_size"],
        "num_circuits": out["num_circuits"],
        "metrics": out["metrics"],
        "resources": out["resources"],
        "rejection_reason": None,
        "submission_sha256": out["submission_sha256"],
        "verified_shots": out["verified_shots"],
        "runner": out.get("runner"),
        "run_dir": str(Path(run_dir).resolve()),
    }
