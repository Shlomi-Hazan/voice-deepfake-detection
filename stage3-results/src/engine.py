"""Shared experiment engine: inner grouped CV, tuning, thresholds, scoring, saved run records.

For every outer task (a train/eval split from ``splits.py``) the engine uses ONLY the outer
training rows to
  1. build an inner grouped 5-fold CV (``StratifiedGroupKFold`` on components),
  2. choose hyperparameters from the inner out-of-fold (OOF) scores (binary models),
  3. set the threshold tau: EER point of the OOF scores (binary) or the 95th percentile of
     the held-out Real OOF scores (one-class, Real-only everywhere),
  4. fit the final model on the whole outer-training part and score the outer evaluation clips.
Outer-evaluation features and scores never enter steps 1-3 (tested).

Scores are aligned as ``aligned = raw - tau`` per outer fold before any pooling; the IQR variant
divides by the IQR of the inner-OOF Real training scores of the same fold (an implementation
choice: the contract says "Real training scores of the same fold").

The inner-CV assignments are produced in the experiment environment and are NOT hash-pinned
(``StratifiedGroupKFold`` differs between scikit-learn releases), so every run records the
SHA-256 of each task's inner assignment, the seeds and the library versions in its config.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import metrics as M
import splits
from dev_data import DevelopmentAllowlist
from models import ModelSpec

INNER_SPLITS = 5
SCHEMA = "stage3_run_v1"


def derive_seed(*parts) -> int:
    """Deterministic 31-bit seed from a task identity (the contract registers outer seeds only)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) % (2 ** 31)


def inner_assignment(sub: pd.DataFrame, seed: int, real_only: bool) -> np.ndarray:
    """Inner fold index per row of ``sub`` (the outer-training rows). Groups never span two folds."""
    stratum = (sub["dataset"] + "|Real") if real_only else sub["stratum"]
    fold = np.full(len(sub), -1)
    for k, (_, te) in enumerate(StratifiedGroupKFold(INNER_SPLITS, shuffle=True, random_state=seed)
                                .split(sub, stratum, sub["component"])):
        fold[te] = k
    assert (fold >= 0).all()
    assert (pd.Series(fold).groupby(sub["component"].to_numpy()).nunique() == 1).all(), "inner group spans folds"
    return fold


def assignment_hash(uids, folds) -> str:
    rows = sorted(zip(map(str, uids), map(int, folds)))
    return hashlib.sha256(("uid,fold\n" + "".join(f"{u},{f}\n" for u, f in rows)).encode()).hexdigest()


@dataclass
class TaskRecord:
    task: str
    protocol: str
    n_train: int
    n_eval: int
    chosen_params: dict
    grid_results: list
    tau: float
    iqr: float | None
    iqr_undefined_reason: str | None
    inner_seed: int
    inner_assignment_sha256: str
    inner_oof_eer: float | None
    group: str = ""
    n_oof_real: int = 0                 # Real out-of-fold scores behind tau (and the IQR)
    n_oof_fake: int = 0                 # Fake out-of-fold scores behind tau (0 for one-class models)
    n_train_real: int = 0               # Real clips in the outer-training part (n_train is the whole population)
    n_fit_final: int = 0                # rows actually passed to the final fit (Real only for one-class models)
    n_oof_real_by_dataset: dict | None = None   # counts only: Real OOF scores per dataset
    fit_info: dict | None = None        # descriptive facts of the final fitted model (one-class: gamma, support vectors)
    oof_real_stats_by_dataset: dict | None = None   # one-class only: n, median, IQR of Real OOF scores per dataset

    def to_dict(self):
        return self.__dict__.copy()


def real_oof_stats_by_dataset(scores, datasets) -> dict:
    """Descriptive per-dataset statistics of Real out-of-fold scores: count, median and IQR (q75 - q25).

    Training-side diagnostics only; they never feed the threshold rule or any choice. The IQR uses
    ``np.percentile`` (linear) like the pooled IQR and is None below 4 scores, as in ``metrics.real_iqr``.
    """
    scores, datasets = np.asarray(scores, dtype=float), np.asarray(datasets).astype(str)
    out = {}
    for ds in sorted(set(datasets)):
        s = scores[datasets == ds]
        out[ds] = {"n": int(s.size), "median": float(np.median(s)),
                   "iqr": float(np.percentile(s, 75) - np.percentile(s, 25)) if s.size >= 4 else None}
    return out


def run_task(pool: pd.DataFrame, X: np.ndarray, task: splits.Task, spec: ModelSpec, allowlist: DevelopmentAllowlist,
             group: str, repeat: int = -1):
    """Run one outer task. Returns (rows DataFrame, TaskRecord)."""
    allowlist.assert_allowed(pool.iloc[np.concatenate([task.train, task.eval, *task.extra_eval.values()])]["uid"])
    y = pool["label_binary"].to_numpy()
    tr = task.train
    seed = derive_seed("inner", task.protocol, task.name)
    if spec.kind == "binary":
        Xtr, ytr, sub = X[tr], y[tr], pool.iloc[tr]
        folds = inner_assignment(sub, seed, real_only=False)
        inner_uids, inner_folds = sub["uid"].to_numpy(), folds
        grid_results, best = [], None
        for params in spec.grid:
            oof = np.full(len(tr), np.nan)
            for k in range(INNER_SPLITS):
                fit, held = folds != k, folds == k
                oof[held] = spec.factory(**params).fit(Xtr[fit], ytr[fit]).score(Xtr[held])
            m = M.eer_metric(ytr, oof)
            grid_results.append({"params": params, "inner_eer": m.value, "undefined_reason": m.reason})
            if m.defined and (best is None or m.value < best[0]):       # ties keep the earlier (smaller C)
                best = (m.value, params, oof)
        if best is None:
            raise M.Undefined("no hyperparameter setting has a defined inner-CV EER")
        inner_eer, params, oof = best
        tau = M.eer_point_threshold(ytr, oof)
        real_oof = oof[ytr == 0]
        real_datasets = sub["dataset"].to_numpy()[ytr == 0]
        final = spec.factory(**params).fit(Xtr, ytr)
        n_fit = len(tr)
    elif spec.kind == "oneclass":
        if len(spec.grid) != 1:
            raise ValueError("one-class models need a fixed hyperparameter setting (no Fake-label selection)")
        params, grid_results, inner_eer = spec.grid[0], [], None
        real = tr[y[tr] == 0]                                           # Real-only from here on
        Xr, sub = X[real], pool.iloc[real]
        folds = inner_assignment(sub, seed, real_only=True)
        inner_uids, inner_folds = sub["uid"].to_numpy(), folds
        oof = np.full(len(real), np.nan)
        for k in range(INNER_SPLITS):
            fit, held = folds != k, folds == k
            oof[held] = spec.factory(**params).fit(Xr[fit], None).score(Xr[held])
        tau = M.real_quantile_threshold(oof)
        real_oof = oof
        real_datasets = sub["dataset"].to_numpy()
        final = spec.factory(**params).fit(Xr, None)
        n_fit = len(real)
    else:
        raise ValueError(spec.kind)
    try:
        iqr, iqr_reason = M.real_iqr(real_oof), None
    except M.Undefined as exc:
        iqr, iqr_reason = None, str(exc)

    frames = []
    for subset, idx in (("eval", task.eval), *task.extra_eval.items()):
        raw = np.asarray(final.score(X[idx]), dtype=np.float64)       # float32 features -> float32 scores; pool in float64
        if not np.all(np.isfinite(raw)):
            raise M.Undefined("non-finite evaluation scores")
        meta = pool.iloc[idx]
        frames.append(pd.DataFrame({
            "protocol": task.protocol, "group": group, "task": task.name, "repeat": repeat,
            "subset": "eval" if subset == "eval" else subset, "uid": meta["uid"].to_numpy(),
            "dataset": meta["dataset"].to_numpy(), "label_binary": meta["label_binary"].to_numpy(),
            "generator": meta["generator"].to_numpy(), "speaker_id": meta["speaker_id"].to_numpy(),
            "source_group_id": meta["source_group_id"].to_numpy(), "component": meta["component"].to_numpy(),
            "raw": raw, "aligned": M.align(raw, tau),
            "aligned_iqr": M.align(raw, tau, iqr) if iqr is not None else np.nan,
            "tau": tau}))
    record = TaskRecord(task.name, task.protocol, int(len(tr)), int(len(task.eval)), params, grid_results, float(tau),
                        iqr, iqr_reason, seed, assignment_hash(inner_uids, inner_folds), inner_eer,
                        group=group, n_oof_real=int(np.isfinite(real_oof).sum()),
                        n_oof_fake=int(len(oof) - len(real_oof)), n_train_real=int((y[tr] == 0).sum()),
                        n_fit_final=int(n_fit),
                        n_oof_real_by_dataset={str(d): int(n) for d, n in zip(*np.unique(real_datasets, return_counts=True))},
                        fit_info=final.fit_info() if hasattr(final, "fit_info") else None,
                        oof_real_stats_by_dataset=real_oof_stats_by_dataset(real_oof, real_datasets)
                        if spec.kind == "oneclass" else None)
    return pd.concat(frames, ignore_index=True), record


def group_of(task: splits.Task) -> tuple:
    """(group label, repeat) the contract pools over for this task."""
    m = task.meta
    if task.protocol == "p0cv":
        return f"repeat{m['repeat']}", m["repeat"]
    if task.protocol == "p1a":
        return m["held_out_codec"], -1
    if task.protocol == "p1b":
        return m["held_out_system"], -1
    return task.name, -1


def threshold_diagnostics(records) -> dict:
    """Per-task tau with the number of OOF scores behind it, and its spread per unit (no rule changes)."""
    per_task = {r.task: {"group": r.group, "tau": r.tau, "iqr": r.iqr, "iqr_undefined_reason": r.iqr_undefined_reason,
                         "n_oof_real": r.n_oof_real, "n_oof_fake": r.n_oof_fake, "chosen_params": r.chosen_params,
                         "n_train": r.n_train, "n_train_real": r.n_train_real, "n_fit_final": r.n_fit_final,
                         "n_oof_real_by_dataset": r.n_oof_real_by_dataset, "fit_info": r.fit_info,
                         "oof_real_stats_by_dataset": r.oof_real_stats_by_dataset}
                for r in records}
    by_group = {}
    for g in sorted({r.group for r in records}):
        taus = np.array([r.tau for r in records if r.group == g])
        by_group[g] = {"n_tasks": int(taus.size), "tau_min": float(taus.min()), "tau_max": float(taus.max()),
                       "tau_mean": float(taus.mean()), "tau_sd": float(taus.std(ddof=1)) if taus.size > 1 else None}
    return {"per_task": per_task, "by_group": by_group,
            "note": "tau in raw score units of each fold's own model; stability across folds is descriptive"}


def _selection_metadata(spec: ModelSpec, records) -> dict:
    """How hyperparameters were set. Binary models: unchanged since S3.01. One-class: fixed, no tuning."""
    if spec.kind == "binary":
        return {"grid": [dict(g) for g in spec.grid], "metric": "inner-CV pooled OOF EER, ties keep the smaller C"}
    model = spec.factory(**spec.grid[0])
    return {
        "grid": [dict(g) for g in spec.grid],
        "tuning": "none: hyperparameters fixed in advance (contract section 8)",
        "eer_based_selection": False, "metric": None,
        "fake_labels_used": "only to exclude Fake rows from every fit; never in the scaler, the SVM, tau or any choice",
        "estimator_params": model.estimator_params() if hasattr(model, "estimator_params") else None,
        "threshold": {"rule": "quantile of pooled held-out Real inner-CV spoof scores", "q": M.REAL_QUANTILE,
                      "numpy_quantile_method": "linear", "min_real_oof": M.real_quantile_min_count(),
                      "target": "about 5% false alarms on the inner-OOF Real training-score distribution; "
                                "no guarantee on unseen evaluation data"},
        "fit_counts_per_task": {r.task: {"n_outer_train": r.n_train, "n_outer_train_real": r.n_train_real,
                                         "n_fit_final": r.n_fit_final, "n_oof_real": r.n_oof_real} for r in records},
        "real_oof_diagnostics_per_task": {
            r.task: {"tau": r.tau, "pooled_iqr": r.iqr, "by_dataset": r.oof_real_stats_by_dataset} for r in records},
        "real_oof_diagnostics_note": "descriptive statistics of Real-only training-side OOF scores; "
                                     "never used for the threshold rule or any choice",
    }


@dataclass
class RunResult:
    table: pd.DataFrame
    records: list
    config: dict


def git_info(repo_root=None) -> dict:
    repo_root = repo_root or splits.REPO_ROOT

    def git(*a):
        r = subprocess.run(["git", "-C", str(repo_root), *a], capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else None
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def run_experiment(pool, X, tasks, spec: ModelSpec, allowlist, *, label: str, protocol: str,
                   extractor_info: dict | None = None, feature_sha256: str | None = None,
                   protocol_assignments: dict | None = None) -> RunResult:
    """Run every task; return the score table, per-task records and the run configuration."""
    if label not in ("smoke", "stage3"):
        raise ValueError("label must be 'smoke' or 'stage3'")
    frames, records = [], []
    for task in tasks:
        group, repeat = group_of(task)
        rows, rec = run_task(pool, X, task, spec, allowlist, group, repeat)
        frames.append(rows)
        records.append(rec)
    table = pd.concat(frames, ignore_index=True)
    table.insert(0, "run_label", label)            # a smoke table can never pass as a protocol result
    inner_digest = hashlib.sha256("\n".join(f"{r.task}:{r.inner_assignment_sha256}" for r in records).encode()).hexdigest()
    config = {
        "schema": SCHEMA, "label": label, "protocol": protocol, "model": spec.describe(),
        "tasks": [t.name for t in tasks],
        "pool": {"clips": int(len(pool)), "uid_set_sha256": hashlib.sha256("\n".join(sorted(pool["uid"])).encode()).hexdigest()},
        "features": {"extractor": extractor_info, "matrix_sha256": feature_sha256},
        "protocol_assignments": protocol_assignments or {},
        "inner_cv": {"n_splits": INNER_SPLITS, "splitter": "StratifiedGroupKFold(shuffle=True)",
                     "seed_rule": "sha256('inner|protocol|task')[:8] mod 2^31", "groups": "components",
                     "pinned": False, "scikit_learn": splits.versions()["scikit-learn"],
                     "assignments_digest_sha256": inner_digest,
                     "per_task": {r.task: {"seed": r.inner_seed, "assignment_sha256": r.inner_assignment_sha256} for r in records}},
        "thresholds": {"binary": "EER point of inner-CV OOF scores of the selected setting",
                       "oneclass": "95th percentile of held-out Real inner-CV scores (Real-only)",
                       "alignment": "aligned = raw - tau_fold; decisions at aligned >= 0",
                       "iqr_sensitivity": "aligned / IQR(inner-OOF Real training scores of the same fold)"},
        "selection": _selection_metadata(spec, records),
        "chosen_per_task": {r.task: r.chosen_params for r in records},
        "environment": splits.versions(), "git": git_info(),
    }
    identity = {k: v for k, v in config.items() if k not in ("git",)}
    config["run_id"] = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:12]
    return RunResult(table, records, config)


def save_run(result: RunResult, out_root, metrics: dict, name: str | None = None) -> Path:
    """Write config.json, thresholds.json, metrics.json (aggregates) and scores.csv (per clip, private)."""
    cfg = result.config
    folder = Path(out_root) / (name or f"{cfg['label']}_{cfg['model']['model_id']}_{cfg['protocol']}_{cfg['run_id']}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(cfg, indent=2, default=str) + "\n", encoding="utf-8")
    (folder / "thresholds.json").write_text(json.dumps([r.to_dict() for r in result.records], indent=2, default=str) + "\n",
                                            encoding="utf-8")
    payload = {"label": cfg["label"], "run_id": cfg["run_id"], "metrics": metrics}
    if cfg["label"] == "smoke":
        payload["notice"] = "smoke run: plumbing check only, NOT a result"
    (folder / "metrics.json").write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    result.table.to_csv(folder / "scores.csv", index=False)          # per-clip: private, git-ignored
    return folder
