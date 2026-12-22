"""Command line: ``python -m dfthcopt <command>``.

  cache                      build the cached reference integrals (once, ~10 s)
  score  FACTORIZATION.npz   proxy score (metrics + exact reference-QROM costs); logged
  exact  FACTORIZATION.npz   unquantized metrics: fit quality and lambda_eff terms
  costs  --shape R B C ...   data-independent T, Q, T*Q for shapes and precisions
  verify RUN_DIR             official kickmix verifier (native or Docker); logged
  kaggle stage|push|status|fetch   official verifier on Kaggle CPU (private kernel)
  frontier probe NPZ|show    Stage A: repair, single cuts, frontier store (runs/frontier/)
  log                        leaderboard of runs/log.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from dfthcopt import runlog


def _fmt_summary(result: dict) -> str:
    m, r = result.get("metrics", {}), result.get("resources", {})
    lines = []
    shape = "x".join(map(str, result.get("shape", [])))
    if result.get("brot") is None:
        lines.append(f"shape {shape}  (unquantized: exact eigenvectors and normalized U)")
    else:
        lines.append(f"shape {shape}  A={result.get('num_vectors')}  brot={result.get('brot')}  "
                     f"J={result.get('batch_size')}  K={result.get('num_circuits')}  "
                     f"tree={result.get('tree', '?')}  words={result.get('words_source', '?')}"
                     + ("  (brot inferred)" if result.get("brot_inferred") else ""))
    if m:
        lines.append(f"error_1 {1e3 * m['error_1']:.3f} mHa   error_2 {1e3 * m['error_2']:.3f} mHa   "
                     f"Lambda {m['Lambda']:.4f}   E_gap {m['E_gap']:.6f}   lambda_eff {m['lambda_eff']:.5f}")
    if r:
        lines.append(f"T = {r['toffoli']:.0f}  (ANGLES {r['angles_toffoli']:.0f}, heuristic {r['heuristic_toffoli']}: "
                     f"outer {r['outer_state_prep_toffoli']}, inner {r['inner_state_prep_toffoli']}, "
                     f"givens {r['givens_rotations_toffoli']})")
        lines.append(f"Q = {r['qubits']}  (persistent {r['persistent_qubits']}, shared temp {r['temporary_qubits']}; "
                     f"ANGLE circuit {r['angles_qubits']} qubits, cap ok: {r['angles_within_cap']})")
    if "margins" in result:
        g = result["margins"]
        lines.append(f"margins: error_1 {g['error_1_mHa']:+.3f} mHa, error_2 {g['error_2_mHa']:+.3f} mHa, "
                     f"E_gap {g['E_gap_mHa']:+.2f} mHa")
    if "decomposition" in result:
        d = result["decomposition"]
        lines.append(f"lambda_eff^2 = E_gap*(|c0| + 2P + 2sigma): |c0| {abs(d['c0']):.3f}, P {d['P']:.4f}, "
                     f"sigma {d['sigma']:.3f} (mixed-sign {100 * d['mixed_sign_fraction']:.0f}%), "
                     f"floor {d['lambda_eff_floor']:.4f}")
    score = result.get("score")
    if score is not None:
        lines.append(f"SCORE {score:.6e}" if math.isfinite(score) else
                     f"REJECTED: {result.get('rejection_reason')}")
    return "\n".join(lines)


def cmd_cache(args) -> None:
    from dfthcopt.refcache import build_reference_cache

    print(build_reference_cache(force=args.force))


def cmd_score(args) -> None:
    from dfthcopt import proxy

    result = proxy.score_factorization(
        args.factorization, args.brot, tree=args.tree, batch_size=args.J,
        reencode=args.reencode, angles="dense" if args.dense else "reference",
    )
    print(json.dumps(runlog._jsonable(result), indent=2) if args.json else _fmt_summary(result))
    if not args.no_log:
        entry = runlog.record(result, kind="proxy", label=args.label, factorization=args.factorization,
                              notes=args.notes)
        print(f"logged {entry['id']} -> runs/log.jsonl", file=sys.stderr)


def cmd_exact(args) -> None:
    from dfthcopt import proxy

    result = proxy.exact_metrics(args.factorization)
    print(json.dumps(runlog._jsonable(result), indent=2) if args.json else _fmt_summary(result))


def cmd_costs(args) -> None:
    from dfthcopt import costs

    rows = []
    for R, B, C in args.shape:
        for b in args.brot:
            try:
                r = costs.shape_costs(R, B, C, b, args.J)
            except ValueError as error:
                print(f"{R}x{B}x{C} brot={b}: {error}", file=sys.stderr)
                continue
            rows.append(((R, B, C), b, r))
    base = costs.shape_costs(65, 60, 60, 12)["toffoli_x_qubits"]
    rows.sort(key=lambda row: row[2]["toffoli_x_qubits"])
    print(f"{'shape':>12} {'brot':>4} {'J':>3} {'K':>3} {'A':>6} {'T':>7} {'T_ang':>7} {'T_heur':>6} "
          f"{'Q':>5} {'Q_tmp':>5} {'ang_q':>5} {'TQ/base':>8}")
    for (R, B, C), b, r in rows:
        print(f"{f'{R}x{B}x{C}':>12} {b:>4} {r['batch_size']:>3} {r['num_circuits']:>3} {r['num_vectors']:>6} "
              f"{r['toffoli']:>7.0f} {r['angles_toffoli']:>7.0f} {r['heuristic_toffoli']:>6} {r['qubits']:>5} "
              f"{r['temporary_qubits']:>5} {r['angles_qubits']:>5} {r['toffoli_x_qubits'] / base:>8.3f}")
    print("TQ/base is T*Q relative to the baseline shape 65x60x60 at brot 12 "
          "(dense ANGLES; multiply by lambda_eff ~ 47-49.5 for the score).")


def cmd_verify(args) -> None:
    from dfthcopt import official

    out = official.verify(args.run_dir, salt=args.salt, shots_per_address=args.shots,
                          runner=args.runner)
    print(json.dumps(out, indent=2) if args.json else
          (f"{out['status']} score={out.get('score')} lambda_eff={out.get('lambda_eff')} "
           f"T={out.get('toffoli_count')} Q={out.get('num_qubits')} runner={out['runner']}"
           if out.get("status") == "PASS" else f"FAIL: {out.get('error')} (runner={out['runner']})"))
    if not args.no_log:
        result = official.to_log_result(out, args.run_dir)
        entry = runlog.record(result, kind="official", label=args.label,
                              factorization=Path(args.run_dir) / "submission.npz", notes=args.notes,
                              extra={"salt_used": bool(args.salt)})
        print(f"logged {entry['id']} -> runs/log.jsonl", file=sys.stderr)
    if out.get("status") != "PASS":
        sys.exit(1)


def cmd_kaggle(args) -> None:
    from dfthcopt import kaggle_runner as kr

    if args.action == "stage":
        if not args.items and not args.baseline:
            sys.exit("stage needs candidate directories (NAME=DIR or DIR) and/or --baseline")
        cands = []
        for item in args.items:
            name, _, path = item.rpartition("=") if "=" in item else (Path(item).resolve().name, "", item)
            cands.append((name, Path(path)))
        root = kr.stage(cands, user=args.user or kr.username(), salt=args.salt,
                        shots_per_address=args.shots, seed=args.seed,
                        include_baseline=args.baseline, label=args.label, notes=args.notes)
        size = sum(f.stat().st_size for f in (root / "dataset").rglob("*") if f.is_file())
        print(f"staged job {root.name}: {len(cands)} candidate(s){' + baseline' if args.baseline else ''}, "
              f"{size / 1e6:.1f} MB -> {root}")
    elif args.action == "push":
        print(json.dumps(kr.push(_one(args)), indent=1))
    elif args.action == "status":
        print(kr.status(_one(args)))
    elif args.action == "fetch":
        res = kr.fetch(_one(args), log=not args.no_log)
        print(f"platform: {res.get('platform')}")
        for item in res["results"]:
            out = item["verifier"]
            print(f"{item['name']}: {out.get('status')} score={out.get('score')} lambda_eff={out.get('lambda_eff')} "
                  f"T={out.get('toffoli_count')} Q={out.get('num_qubits')} ({item['seconds']:.1f} s)"
                  + (f" logged {item['log_id']}" if item.get("log_id") else ""))


def _one(args) -> str:
    if len(args.items) != 1:
        sys.exit(f"{args.action} needs exactly one JOB_ID")
    return args.items[0]


def cmd_frontier(args) -> None:
    from dfthcopt import frontier

    if args.action == "probe":
        if not args.npz:
            sys.exit("probe needs an NPZ")
        frontier.probe(args.npz, cuts=args.cuts, repair_cycles=args.cycles, seconds=args.seconds,
                       label=args.label)
    else:
        for entry in frontier.read()[-args.top:]:
            print(frontier.fmt(entry))


def cmd_log(args) -> None:
    print(runlog.leaderboard(runlog.read(), top=args.top, kind=args.kind))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m dfthcopt", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("cache", help="build the reference-integral cache")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_cache)

    p = sub.add_parser("score", help="proxy-score a factorization npz")
    p.add_argument("factorization", type=Path)
    p.add_argument("--brot", type=int, help="bits per word (inferred from stored words if omitted)")
    p.add_argument("--tree", default="auto", help="auto | log_depth | path | from_npz")
    p.add_argument("--J", type=int, help="words per circuit (default: max under the qubit cap)")
    p.add_argument("--reencode", action="store_true", help="ignore stored angle_words; round U afresh")
    p.add_argument("--dense", action="store_true", help="assume A-2 Toffolis per circuit (skip QROM count)")
    p.add_argument("--label", default="")
    p.add_argument("--notes", default="")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("exact", help="unquantized metrics of a factorization")
    p.add_argument("factorization", type=Path)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_exact)

    p = sub.add_parser("costs", help="data-independent cost table")
    p.add_argument("--shape", type=int, nargs=3, action="append", metavar=("R", "B", "C"),
                   default=None, help="repeatable")
    p.add_argument("--brot", type=int, nargs="+", default=[12])
    p.add_argument("--J", type=int)
    p.set_defaults(func=cmd_costs)

    p = sub.add_parser("verify", help="official verifier on a submission directory")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--salt", default="")
    p.add_argument("--shots", type=int, default=None, help="shots per address (default: verifier's 64)")
    p.add_argument("--runner", choices=["auto", "native", "docker"], default="auto")
    p.add_argument("--label", default="")
    p.add_argument("--notes", default="")
    p.add_argument("--no-log", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("kaggle", help="official verifier on Kaggle CPU via a private kernel")
    p.add_argument("action", choices=["stage", "push", "status", "fetch"])
    p.add_argument("items", nargs="*", help="stage: [NAME=]DIR ...; push/status/fetch: JOB_ID")
    p.add_argument("--baseline", action="store_true", help="also verify the competition's sample submission")
    p.add_argument("--salt", default="")
    p.add_argument("--shots", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--user", default="", help="Kaggle username (default: from the Kaggle CLI config)")
    p.add_argument("--label", default="")
    p.add_argument("--notes", default="")
    p.add_argument("--no-log", action="store_true")
    p.set_defaults(func=cmd_kaggle)

    p = sub.add_parser("frontier", help="Stage A frontier: probe a table, or show the store")
    p.add_argument("action", choices=["probe", "show"])
    p.add_argument("npz", nargs="?", type=Path)
    p.add_argument("--cuts", default="BRCb", help="which single cuts to try (B, R, C, b)")
    p.add_argument("--cycles", type=int, default=4, help="repair cycles (w refit + word descent)")
    p.add_argument("--seconds", type=float, default=900.0, help="time cap per repair")
    p.add_argument("--label", default="")
    p.add_argument("--top", type=int, default=40)
    p.set_defaults(func=cmd_frontier)

    p = sub.add_parser("log", help="leaderboard")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--kind", choices=["proxy", "official"])
    p.set_defaults(func=cmd_log)

    args = parser.parse_args(argv)
    if args.command == "costs" and args.shape is None:
        args.shape = [[65, 60, 60]]
    args.func(args)


if __name__ == "__main__":
    main()
