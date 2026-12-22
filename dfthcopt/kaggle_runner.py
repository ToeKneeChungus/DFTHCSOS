"""Official verification on Kaggle CPU (native x86-64, internet off).

Workflow (one job = one batch of candidate submission directories):

  stage   copy candidates into runs/kaggle/<job>/dataset/candidates/<name>/ and write
          jobs.json, dataset-metadata.json and the kernel folder (verify_kernel.py and
          kernel-metadata.json). Local only.
  push    create or version the PRIVATE dataset <user>/dfthcopt-jobs, wait until it is
          ready, then push the PRIVATE kernel <user>/dfthcopt-verify, which starts a run.
          Outward-facing: it uploads to the user's Kaggle account.
  status  kaggle kernels status.
  fetch   download the kernel output into runs/kaggle/<job>/output/ and log every
          candidate to runs/log.jsonl as kind="official" with runner="kaggle".

Kaggle runs one version of a kernel at a time and attaches the latest dataset
version, so jobs run one after another. Nothing is ever submitted to the competition.

The Kaggle CLI is taken from $DFTHCOPT_KAGGLE_CLI, else `kaggle` on PATH.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dfthcopt import official, runlog
from dfthcopt.paths import PROJECT_ROOT, RUNS_DIR, SAMPLE_SUBMISSION_DIR

COMPETITION = "google-verifiable-quantum-circuit-compilation"
DATASET_SLUG = "dfthcopt-jobs"
KERNEL_SLUG = "dfthcopt-verify"
KERNEL_SOURCE = PROJECT_ROOT / "kaggle" / "verify_kernel.py"
JOBS_DIR = RUNS_DIR / "kaggle"
CANDIDATE_FILES = ("submission.npz",)
CANDIDATE_GLOBS = ("angle_k_*.kmb", "angle_k_*.kmx")


class KaggleRunnerError(RuntimeError):
    pass


def _cli() -> str:
    exe = os.environ.get("DFTHCOPT_KAGGLE_CLI") or shutil.which("kaggle")
    if not exe:
        raise KaggleRunnerError("Kaggle CLI not found: set DFTHCOPT_KAGGLE_CLI or put `kaggle` on PATH")
    return exe


def _run(args: list[str], check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run([_cli(), *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise KaggleRunnerError(f"kaggle {' '.join(args)} failed:\n{proc.stdout}\n{proc.stderr}")
    return proc


def username() -> str:
    """Kaggle username from $KAGGLE_USERNAME or `kaggle config view`."""
    if os.environ.get("KAGGLE_USERNAME"):
        return os.environ["KAGGLE_USERNAME"]
    for line in _run(["config", "view"]).stdout.splitlines():
        line = line.strip().lstrip("- ")
        if line.startswith("username:"):
            return line.split(":", 1)[1].strip()
    raise KaggleRunnerError("could not read the Kaggle username from `kaggle config view`")


def _candidate_files(run_dir: Path) -> list[Path]:
    files = [run_dir / name for name in CANDIDATE_FILES]
    for pattern in CANDIDATE_GLOBS:
        files += sorted(run_dir.glob(pattern))
    missing = [f for f in files if not f.is_file()]
    if missing or len(files) == 1:
        raise FileNotFoundError(f"{run_dir}: needs submission.npz and angle_k_* circuits")
    return files


def job_dir(job_id: str) -> Path:
    return JOBS_DIR / job_id


def stage(
    candidates: list[tuple[str, Path]],
    *,
    user: str,
    salt: str = "",
    shots_per_address: int | None = None,
    seed: int | None = None,
    include_baseline: bool = False,
    label: str = "",
    notes: str = "",
) -> Path:
    """Build the dataset and kernel folders for one job; returns the job directory."""
    job_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    root = job_dir(job_id)
    data = root / "dataset"
    entries = []
    names = set()
    for name, run_dir in candidates:
        run_dir = Path(run_dir).resolve()
        if name in names or not name.replace("-", "").replace("_", "").isalnum():
            raise ValueError(f"candidate names must be unique and [A-Za-z0-9_-]: {name!r}")
        names.add(name)
        dest = data / "candidates" / name
        dest.mkdir(parents=True)
        for f in _candidate_files(run_dir):
            shutil.copy2(f, dest / f.name)
        entries.append({
            "name": name,
            "source": str(run_dir),
            "npz_sha256": runlog.file_sha256(run_dir / "submission.npz"),
            "salt": salt,
            "shots_per_address": shots_per_address,
            "seed": seed,
        })
    jobs = {"job_id": job_id, "created": datetime.now(timezone.utc).isoformat(),
            "label": label, "notes": notes, "include_baseline": include_baseline,
            "candidates": entries}
    (data / "candidates").mkdir(parents=True, exist_ok=True)
    (data / "candidates" / "README.txt").write_text(f"dfthcopt job {job_id}\n")  # keeps the folder when empty
    (data / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (data / "dataset-metadata.json").write_text(json.dumps({
        "title": DATASET_SLUG, "id": f"{user}/{DATASET_SLUG}",
        "licenses": [{"name": "other"}],
    }, indent=1))

    kernel = root / "kernel"
    kernel.mkdir()
    shutil.copy2(KERNEL_SOURCE, kernel / KERNEL_SOURCE.name)
    (kernel / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{KERNEL_SLUG}",
        "title": KERNEL_SLUG,
        "code_file": KERNEL_SOURCE.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [f"{user}/{DATASET_SLUG}"],
        "competition_sources": [COMPETITION],
        "kernel_sources": [],
    }, indent=1))
    return root


def _dataset_exists(ref: str) -> bool:
    return _run(["datasets", "status", ref], check=False).returncode == 0


def push(job_id: str, *, wait_dataset: float = 900) -> dict[str, str]:
    """Upload the job's dataset (private) and push the kernel (private). Starts a run."""
    root = job_dir(job_id)
    data, kernel = root / "dataset", root / "kernel"
    ref = json.loads((data / "dataset-metadata.json").read_text())["id"]
    if _dataset_exists(ref):
        _run(["datasets", "version", "-p", str(data), "-m", f"job {job_id}", "-r", "zip", "-q"])
    else:
        _run(["datasets", "create", "-p", str(data), "-r", "zip", "-q"])  # private by default
    deadline = time.time() + wait_dataset
    while True:
        status = _run(["datasets", "status", ref], check=False).stdout.strip().lower()
        if "ready" in status:
            break
        if "error" in status or time.time() > deadline:
            raise KaggleRunnerError(f"dataset {ref} not ready: {status!r}")
        time.sleep(15)
    out = _run(["kernels", "push", "-p", str(kernel)]).stdout.strip()
    (root / "pushed.json").write_text(json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                                                  "dataset": ref, "kernel_push": out}, indent=1))
    return {"dataset": ref, "kernel_push": out}


def kernel_ref(job_id: str) -> str:
    return json.loads((job_dir(job_id) / "kernel" / "kernel-metadata.json").read_text())["id"]


def status(job_id: str) -> str:
    return _run(["kernels", "status", kernel_ref(job_id)]).stdout.strip()


def fetch(job_id: str, *, log: bool = True, log_path: Path | None = None) -> dict[str, Any]:
    """Download results.json for the job and log each candidate. Checks the job id matches."""
    root = job_dir(job_id)
    out_dir = root / "output"
    out_dir.mkdir(exist_ok=True)
    _run(["kernels", "output", kernel_ref(job_id), "-p", str(out_dir), "--force"])
    results_path = out_dir / "results.json"
    if not results_path.is_file():
        raise KaggleRunnerError(f"no results.json in the kernel output ({out_dir})")
    results = json.loads(results_path.read_text())
    if results.get("job_id") != job_id:
        raise KaggleRunnerError(f"kernel output belongs to job {results.get('job_id')}, not {job_id} "
                                "(a later push overwrote it, or the run has not finished)")
    if log:
        jobs = json.loads((root / "dataset" / "jobs.json").read_text())
        sources = {c["name"]: Path(c["source"]) for c in jobs["candidates"]}
        salts = {c["name"]: c.get("salt") for c in jobs["candidates"]}
        sources["__baseline__"] = SAMPLE_SUBMISSION_DIR  # same bytes as the competition mount
        for item in results["results"]:
            name, out = item["name"], item["verifier"]
            result = official.to_log_result(out, sources[name])
            result["seconds"] = item["seconds"]
            entry = runlog.record(result, kind="official", label=f"{jobs.get('label') or job_id}:{name}",
                                  factorization=sources[name] / "submission.npz", notes=jobs.get("notes", ""),
                                  extra={"salt_used": bool(salts.get(name)),
                                         "kaggle_job": job_id, "platform": results.get("platform")},
                                  log_path=log_path or runlog.RUN_LOG)
            item["log_id"] = entry["id"]
    return results
