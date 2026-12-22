"""Kaggle runner: staging, the kernel script (against a fake /kaggle/input with a stub
verifier), and fetch/logging (against a stub Kaggle CLI). No network, no kickmix."""

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from dfthcopt import kaggle_runner as kr
from dfthcopt.paths import PROJECT_ROOT, SAMPLE_SUBMISSION_DIR

STUB_VERIFY = '''
import json, sys, hashlib
from pathlib import Path
d = Path(sys.argv[1])
sha = hashlib.sha256((d / "submission.npz").read_bytes()).hexdigest()
print(json.dumps({"status": "PASS", "score": 1.0, "lambda_eff": 47.0, "toffoli_count": 10.0,
                  "num_qubits": 5, "brot": 12, "batch_size": 8, "num_circuits": 10,
                  "metrics": {"error_1": 0.0}, "resources": {"toffoli": 10.0}, "submission_sha256": sha,
                  "verified_shots": 1, "argv": sys.argv[2:]}))
'''


@pytest.fixture()
def isolated_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(kr, "JOBS_DIR", tmp_path / "jobs")
    return tmp_path


def _stage(tmp_path):
    return kr.stage([("base", SAMPLE_SUBMISSION_DIR)], user="someone", salt="s1", seed=3,
                    include_baseline=True, label="t")


def test_stage_layout(isolated_jobs):
    root = _stage(isolated_jobs)
    data, kernel = root / "dataset", root / "kernel"
    jobs = json.loads((data / "jobs.json").read_text())
    assert jobs["candidates"][0]["salt"] == "s1" and jobs["include_baseline"]
    staged = sorted(p.name for p in (data / "candidates" / "base").iterdir())
    original = sorted(p.name for p in SAMPLE_SUBMISSION_DIR.iterdir()
                      if p.name == "submission.npz" or p.name.startswith("angle_k_"))
    assert staged == original
    meta = json.loads((kernel / "kernel-metadata.json").read_text())
    assert meta["is_private"] and not meta["enable_internet"] and not meta["enable_gpu"]
    assert meta["dataset_sources"] == ["someone/dfthcopt-jobs"]
    assert meta["competition_sources"] == [kr.COMPETITION]
    assert (kernel / meta["code_file"]).is_file()


def test_stage_rejects_bad_names(isolated_jobs):
    with pytest.raises(ValueError):
        kr.stage([("a/b", SAMPLE_SUBMISSION_DIR)], user="u")


def _fake_input(tmp_path, root):
    inp = tmp_path / "input"
    comp = inp / kr.COMPETITION
    (comp / "verifiers" / "dfthcsos").mkdir(parents=True)
    (comp / "verifiers" / "dfthcsos" / "verify.py").write_text(STUB_VERIFY)
    (comp / "kickmix").mkdir()
    (comp / "kickmix" / "kickmix.so").write_bytes(b"")
    shutil.copytree(SAMPLE_SUBMISSION_DIR, comp / "sample_submission" / "dfthcsos")
    shutil.copytree(root / "dataset", inp / "dfthcopt-jobs")
    return inp


def _run_kernel(tmp_path, root):
    inp = _fake_input(tmp_path, root)
    work = tmp_path / "working"
    work.mkdir()
    env = dict(os.environ, DFTHCOPT_KAGGLE_INPUT=str(inp), DFTHCOPT_KAGGLE_OUTPUT=str(work))
    proc = subprocess.run([sys.executable, "-I", str(root / "kernel" / "verify_kernel.py")],
                          env=env, capture_output=True, text=True, cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    return work / "results.json"


def test_kernel_script_end_to_end(isolated_jobs):
    root = _stage(isolated_jobs)
    results = json.loads(_run_kernel(isolated_jobs, root).read_text())
    assert results["job_id"] == root.name
    names = [r["name"] for r in results["results"]]
    assert names == ["__baseline__", "base"]
    cand = results["results"][1]["verifier"]
    assert cand["status"] == "PASS" and cand["runner"] == "kaggle"
    assert cand["argv"] == ["--salt", "s1", "--seed", "3"]


def test_fetch_logs_with_stub_cli(isolated_jobs, monkeypatch):
    root = _stage(isolated_jobs)
    results_file = _run_kernel(isolated_jobs, root)
    cli = isolated_jobs / "kaggle_stub.py"
    cli.write_text(
        "#!" + sys.executable + "\n"
        "import sys, shutil\n"
        "a = sys.argv[1:]\n"
        "if a[:2] == ['kernels', 'output']:\n"
        f"    shutil.copy({str(results_file)!r}, a[a.index('-p') + 1])\n"
    )
    cli.chmod(cli.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("DFTHCOPT_KAGGLE_CLI", str(cli))
    log = isolated_jobs / "log.jsonl"
    res = kr.fetch(root.name, log_path=log)
    assert all("log_id" in r for r in res["results"])
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(entries) == 2 and all(e["kind"] == "official" for e in entries)
    assert all(e["extra"]["kaggle_job"] == root.name and e["runner"] == "kaggle" for e in entries)
    assert entries[1]["factorization"]["sha256"] == kr.runlog.file_sha256(SAMPLE_SUBMISSION_DIR / "submission.npz")


def test_fetch_rejects_other_job(isolated_jobs, monkeypatch):
    root = _stage(isolated_jobs)
    other = isolated_jobs / "other.json"
    other.write_text(json.dumps({"job_id": "nope", "results": []}))
    cli = isolated_jobs / "kaggle_stub2.py"
    cli.write_text("#!" + sys.executable + "\nimport sys, shutil\na = sys.argv[1:]\n"
                   f"shutil.copy({str(other)!r}, a[a.index('-p') + 1] + '/results.json')\n")
    cli.chmod(cli.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("DFTHCOPT_KAGGLE_CLI", str(cli))
    with pytest.raises(kr.KaggleRunnerError, match="belongs to job nope"):
        kr.fetch(root.name, log=False)


def test_fetch_baseline_only_job(isolated_jobs, monkeypatch):
    root = kr.stage([], user="someone", include_baseline=True)
    results_file = _run_kernel(isolated_jobs, root)
    cli = isolated_jobs / "kaggle_stub3.py"
    cli.write_text("#!" + sys.executable + "\nimport sys, shutil\na = sys.argv[1:]\n"
                   f"shutil.copy({str(results_file)!r}, a[a.index('-p') + 1])\n")
    cli.chmod(cli.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("DFTHCOPT_KAGGLE_CLI", str(cli))
    res = kr.fetch(root.name, log_path=isolated_jobs / "log.jsonl")
    assert [r["name"] for r in res["results"]] == ["__baseline__"] and "log_id" in res["results"][0]
