"""dfthcopt official-verify kernel (runs on Kaggle CPU, internet off).

Inputs (attached by kernel-metadata.json):
  * the competition data (verifiers/, kickmix/, sample_submission/);
  * the private jobs dataset: jobs.json plus candidates/<name>/{angle_k_*.kmb|kmx, submission.npz}.

For each candidate in jobs.json it runs ``verifiers/dfthcsos/verify.py`` with the
requested salt, shots and seed, and records the verifier's JSON unchanged, plus
wall time. It writes /kaggle/working/results.json. Self-contained: stdlib only.
"""

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path(os.environ.get("DFTHCOPT_KAGGLE_INPUT", "/kaggle/input"))  # override for local tests
OUT = Path(os.environ.get("DFTHCOPT_KAGGLE_OUTPUT", "/kaggle/working")) / "results.json"


def find_one(pattern, predicate):
    for path in sorted(INPUT.rglob(pattern)):
        if predicate(path):
            return path
    raise FileNotFoundError(f"no {pattern} under {INPUT} matching the predicate")


verify_py = find_one("verify.py", lambda p: p.parent.name == "dfthcsos" and p.parent.parent.name == "verifiers")
verifiers = verify_py.parent.parent
kickmix = find_one("kickmix.so", lambda p: p.parent.name == "kickmix").parent
jobs_json = find_one("jobs.json", lambda p: (p.parent / "candidates").is_dir())
jobs = json.loads(jobs_json.read_text())

env = dict(os.environ)
env["PYTHONPATH"] = os.pathsep.join([str(kickmix), str(verifiers), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)

candidates = list(jobs["candidates"])
if jobs.get("include_baseline"):
    sample = verifiers.parent / "sample_submission" / "dfthcsos"
    candidates.insert(0, {"name": "__baseline__", "path": str(sample)})

results = {
    "job_id": jobs["job_id"],
    "platform": {
        "python": sys.version,
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "processor": platform.processor(),
    },
    "results": [],
}
for cand in candidates:
    run_dir = Path(cand["path"]) if "path" in cand else jobs_json.parent / "candidates" / cand["name"]
    args = [sys.executable, "-u", "dfthcsos/verify.py", str(run_dir)]
    if cand.get("salt"):
        args += ["--salt", cand["salt"]]
    if cand.get("shots_per_address") is not None:
        args += ["--shots-per-address", str(cand["shots_per_address"])]
    if cand.get("seed") is not None:
        args += ["--seed", str(cand["seed"])]
    start = time.time()
    proc = subprocess.run(args, cwd=verifiers, env=env, capture_output=True, text=True)
    seconds = time.time() - start
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError:
        out = {"status": "ERROR", "returncode": proc.returncode,
               "stdout_tail": proc.stdout[-4000:], "stderr_tail": proc.stderr[-4000:]}
    out["runner"] = "kaggle"
    entry = {"name": cand["name"], "seconds": seconds, "verifier": out}
    results["results"].append(entry)
    print(f"{cand['name']}: {out.get('status')} score={out.get('score')} "
          f"lambda_eff={out.get('lambda_eff')} T={out.get('toffoli_count')} "
          f"Q={out.get('num_qubits')} ({seconds:.1f} s)", flush=True)
    OUT.write_text(json.dumps(results, indent=1))  # incremental, survives a timeout

print("wrote", OUT)
