"""Experiment entry point (shared engine; M0, M1, M2).

Two clearly separated modes for M0:

  m0-historical   Stage 1 configuration (Train -> Validation, C=1, predict_proba), then verify_m0.py.
  stage3 --model {M0,M1,M2}
                  Evaluation Contract v1.0 rules: outer protocol, inner grouped CV, C from the grid,
                  threshold from training data, aligned pooling.  Use --smoke in S3.01: the output is
                  labelled "smoke", written to the git-ignored OUTPUT_DIR and its numbers are not results.

Usage (pinned experiment environment, DATA_DIR set):
    python stage3-results/src/run_experiment.py m0-historical
    python stage3-results/src/run_experiment.py stage3 --model M0 --protocol all --smoke
    python stage3-results/src/run_experiment.py stage3 --model M1 --protocol p0cv --smoke
    python stage3-results/src/run_experiment.py fetch-checkpoint --model M2   # once: pinned wav2vec 2.0 files
    python stage3-results/src/run_experiment.py stage3 --model M2 --protocol p0cv --smoke
(``m0-stage3`` is kept as an alias of ``stage3 --model M0``.)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402
import evaluation  # noqa: E402
import metrics as M  # noqa: E402
import m0_historical  # noqa: E402
import splits  # noqa: E402
from config import get_data_dir, get_output_dir  # noqa: E402
from dev_data import load_development_pool  # noqa: E402
from features import EXTRACTORS, build_matrix, matrix_sha256  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from models import REGISTRY  # noqa: E402

SMOKE_B = 100


def cmd_historical(_args) -> int:
    path = m0_historical.run()
    print("historical M0 metrics written to", path)
    result = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "verify_m0.py"), str(path)])
    return result.returncode


def _smoke_subset(protocol, tasks):
    """Smoke runs exercise every code path on a few tasks only (never the full matrix)."""
    if protocol == "p0cv":
        return [t for t in tasks if t.meta["repeat"] == 0]
    if protocol == "p1a":
        return [t for t in tasks if t.meta["held_out_codec"] == splits.CODECS[0]]
    if protocol == "p1b":
        return [t for t in tasks if t.meta["held_out_system"] == splits.ASV_SYSTEMS[0]]
    return tasks


def cmd_stage3(args) -> int:
    label = "smoke" if args.smoke else "stage3"
    if label == "stage3" and not args.i_know_this_is_a_full_run:
        print("Real (stage3-labelled) runs are not part of this task. Use --smoke.")
        return 2
    spec = REGISTRY[args.model]
    pool, allowlist = load_development_pool()
    extractor = EXTRACTORS[spec.features]()
    t0 = time.time()
    X = build_matrix(pool, extractor, get_data_dir(), get_output_dir() / "feature_cache")
    feat_s = time.time() - t0
    print(f"features: {extractor.name} key {extractor.key()}, matrix {X.shape[0]} x {X.shape[1]} {X.dtype}, "
          f"sha256 {matrix_sha256(X)}")
    protocols = ("p0cv", "p1a", "p1b", "p2") if args.protocol == "all" else (args.protocol,)
    out_root = get_output_dir() / ("smoke" if args.smoke else "stage3_runs")
    status = 0
    for protocol in protocols:
        t0 = time.time()
        tasks = splits.build_tasks(pool, protocol)                 # P1a/P1b: hash match + committed guard
        if args.smoke:
            tasks = _smoke_subset(protocol, tasks)
        names = splits.P0CV_NAMES if protocol == "p0cv" else (protocol,)
        assignments = {}
        for n in names:
            if protocol != "p2":
                a = splits.resolve_assignment(n, pool)
                assignments[n] = {"sha256": a.sha256, "source": a.source}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            result = engine.run_experiment(pool, X, tasks, spec, allowlist, label=label, protocol=protocol,
                                           extractor_info={"name": extractor.name, "key": extractor.key(), **extractor.config()},
                                           feature_sha256=matrix_sha256(X), protocol_assignments=assignments)
        n_conv = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        evals = evaluation.evaluate(protocol, result.table, bootstrap_B=SMOKE_B if args.smoke else M.DEFAULT_BOOTSTRAP_B,
                                    bootstrap_seed=splits.PRIMARY_SEED)
        evals["threshold_diagnostics"] = engine.threshold_diagnostics(result.records)
        folder = engine.save_run(result, out_root, evals)
        problems = _plumbing_checks(protocol, tasks, result)
        print(f"[{label}] {protocol}: {len(tasks)} tasks, {len(result.table)} scored rows, run_id {result.config['run_id']}, "
              f"{time.time() - t0:.1f}s, ConvergenceWarnings {n_conv} -> {'PASS' if not problems else 'FAIL'}")
        for p in problems:
            print("   FAIL", p)
        status += len(problems)
        if args.smoke and protocol == "p0cv":
            status += _bootstrap_plumbing(result.table, spec.model_id)
    print(f"feature extraction/cache time: {feat_s:.1f}s; outputs: {out_root} (git-ignored; per-clip scores are private)")
    print("smoke numbers are plumbing only and are not reported as results" if args.smoke else "")
    return 1 if status else 0


def _plumbing_checks(protocol, tasks, result) -> list:
    t, problems = result.table, []
    if not np.isfinite(t["raw"]).all() or not np.isfinite(t["aligned"]).all():
        problems.append("non-finite scores")
    if not all(np.isfinite(r.tau) for r in result.records):
        problems.append("non-finite threshold")
    if not all(len(r.inner_assignment_sha256) == 64 for r in result.records):
        problems.append("inner assignment hash missing")
    ev = t[t["subset"] == "eval"]
    if ev.groupby(["task", "uid"]).size().max() != 1:
        problems.append("a clip was scored twice inside one task")
    if protocol == "p0cv" and not (ev.groupby("group")["uid"].nunique() == len(ev["uid"].unique())).all():
        problems.append("P0-CV repeat does not cover every development clip")
    if protocol == "p2" and set(t.loc[t["subset"] == "mailabs", "dataset"]) != {"M-AILABS"}:
        problems.append("P2 M-AILABS false-alarm set missing")
    return problems


def _bootstrap_plumbing(table, model_id="M0") -> int:
    """Table-level paired bootstrap of M0 against itself on the partial smoke table (plumbing only)."""
    r = evaluation.paired_table_bootstrap(table, table, "p0cv", require_complete=False, B=M.DEFAULT_BOOTSTRAP_B,
                                          seed=splits.PRIMARY_SEED)
    ok = (r["delta"] == 0 and r["ci_low"] == 0 and r["ci_high"] == 0 and r["n_valid"] + r["n_invalid"] == r["B"]
          and r["scope"].startswith("PARTIAL"))
    print(f"[smoke] table-level paired bootstrap plumbing ({model_id} vs itself, B={r['B']}): valid={r['n_valid']} "
          f"invalid={r['n_invalid']} scope={r['scope']!r} -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def cmd_fetch(args) -> int:
    """One-time download of the pinned checkpoint files of an SSL model (extraction never downloads)."""
    extractor = EXTRACTORS[REGISTRY[args.model].features]()
    if not hasattr(extractor, "download"):
        print(f"{args.model} needs no checkpoint")
        return 0
    extractor.download()
    print(f"{extractor.model_id}@{extractor.revision}: files present and SHA-256 verified")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("m0-historical")
    fetch = sub.add_parser("fetch-checkpoint")
    fetch.add_argument("--model", choices=sorted(REGISTRY), required=True)
    for name in ("stage3", "m0-stage3"):
        s3 = sub.add_parser(name)
        if name == "stage3":
            s3.add_argument("--model", choices=sorted(REGISTRY), required=True)
        s3.add_argument("--protocol", choices=("p0cv", "p1a", "p1b", "p2", "all"), default="all")
        s3.add_argument("--smoke", action="store_true", help="plumbing check on a few tasks; output labelled smoke")
        s3.add_argument("--i-know-this-is-a-full-run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.cmd == "m0-stage3":
        args.model = "M0"
    if args.cmd == "fetch-checkpoint":
        return cmd_fetch(args)
    return cmd_historical(args) if args.cmd == "m0-historical" else cmd_stage3(args)


if __name__ == "__main__":
    raise SystemExit(main())
