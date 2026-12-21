"""Read-only analysis of the frozen Stage 3 run bundles (S3.04).

Every function here reads saved score tables, thresholds and metrics and returns aggregates. Nothing
trains a detector, refits a classifier, extracts a feature, changes or inverts a score, or changes a
threshold. Data locations are passed in by the caller; the comparative-analysis notebook reads them
from the environment variables ``S303_OUTPUT_DIR`` (the frozen S3.03 output folder) and
``S304_ANALYSIS_DIR`` (where the private aggregate tables and figures go). No path is hard-coded.

Conventions (contract sections 6.1-6.2): label 1 = Fake, higher score = more Fake; a clip is flagged
as Fake when its aligned score is >= 0, the model's own pre-set threshold.

**Limitation of every paired interval.** ``evaluation.paired_table_bootstrap`` resamples components
within dataset in the saved predictions of fixed trained models, on fixed evaluation units (for P1a,
the three held-out codecs dac, funcodec and speech_tokenizer). The intervals are conditional on those
predictions: they include neither variation across other codecs or systems, nor retraining, nor
collecting new data. P1a conclusions concern these three codecs. The P1a endpoint is the equal-weight
mean over units (the three held-out codecs).

Comparison classes (contract section 9.1): registered (H1, H1b, H2 on P1a; the only rows with a section
9.2 decision), descriptive (no decision) and exploratory / post hoc (chosen after the S3.03 point
estimates; no decision).
"""
from __future__ import annotations

import hashlib
import json
import math
import stat
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import evaluation as EV
import metrics as M

MODELS = ("M0", "M1", "M2", "M3", "M4")
PROTOCOLS = ("p0cv", "p1a", "p1b", "p2")
P2_DIRECTIONS = ("ASVspoof5->CodecFake", "CodecFake->ASVspoof5")
SCORE_DTYPES = {"uid": str, "speaker_id": str, "source_group_id": str, "component": str, "generator": str}
B = M.DEFAULT_BOOTSTRAP_B                    # 2000 (contract section 9.2)
SEED = 20261219                              # contract section 12, 2026-12-19 "Bootstrap seed"
ROBUSTNESS_SEEDS = (20261220, 20261221, 20261222, 20261223)

LIMITATION = ("Paired intervals resample components within dataset in the saved predictions of fixed trained models "
              "on fixed evaluation units (P1a: the three held-out codecs). They do not include variation across other "
              "codecs or systems, retraining, or new data; P1a conclusions concern these three codecs.")

# contract section 9.1 (registered on P1a; decision rule of section 9.2)
REGISTERED = {"H1": ("M2", "M0", "directional"), "H1b": ("M1", "M0", "two-sided"), "H2": ("M3", "M2", "directional")}
# contract section 9.1: all models are also reported on P0-CV, P1b and P2 as descriptive results; M4 vs M2 on all
DESCRIPTIVE = ((("M2", "M0"), ("p0cv", "p1b", "p2")), (("M1", "M0"), ("p0cv", "p1b", "p2")),
               (("M3", "M2"), ("p0cv", "p1b", "p2")), (("M4", "M2"), ("p0cv", "p1a", "p1b", "p2")))
# chosen after the S3.03 point estimates were seen: exploratory, post hoc, no decision
EXPLORATORY = ((("M1", "M2"), ("p1a", "p0cv", "p1b")), (("M1", "M4"), ("p1a", "p0cv", "p1b")))

BOOK_KEY_PATHS = (("units", "*", "mailabs_false_alarm_by_book"),
                  ("units", "*", "appendix_c", "mailabs_real_flagged_per_narrator_book"),
                  ("units", "*", "fixed_threshold_transfer", "mailabs_false_alarm_by_book"))


# ----------------------------------------------------------------------------------------------- loading
@dataclass
class Bundle:
    model: str
    protocol: str
    folder: Path
    table: pd.DataFrame
    metrics: dict
    thresholds: list


def bundle_folder(runs_dir, model: str, protocol: str) -> Path:
    found = sorted(Path(runs_dir).glob(f"stage3_{model}_{protocol}_*"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected exactly one stage3 bundle for {model}/{protocol}, found {len(found)}")
    return found[0]


def load_bundle(runs_dir, model: str, protocol: str) -> Bundle:
    folder = bundle_folder(runs_dir, model, protocol)
    payload = json.loads((folder / "metrics.json").read_text())
    if payload.get("label") != "stage3":
        raise ValueError(f"{folder.name}: not a stage3-labelled bundle")
    return Bundle(model, protocol, folder, pd.read_csv(folder / "scores.csv", dtype=SCORE_DTYPES),
                  payload["metrics"], json.loads((folder / "thresholds.json").read_text()))


def load_bundles(runs_dir, models=MODELS, protocols=PROTOCOLS) -> dict:
    return {(m, p): load_bundle(runs_dir, m, p) for m in models for p in protocols}


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_frozen(output_dir, expected_manifest_sha256: str, manifest_name: str = "manifest_s3-03.json") -> dict:
    """Manifest hash, every recorded bundle-file SHA-256, and that nothing under stage3_runs is writable."""
    out = Path(output_dir)
    manifest = out / manifest_name
    got = sha256_file(manifest)
    m = json.loads(manifest.read_text())
    checked, mismatches = 0, []
    for run in m["runs"]:
        for name, digest in run["files_sha256"].items():
            checked += 1
            if sha256_file(out / "stage3_runs" / run["folder"] / name) != digest:
                mismatches.append(f"{run['folder']}/{name}")
    root = out / "stage3_runs"
    writable = [str(p.relative_to(out)) for p in (root, *root.rglob("*"))
                if p.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)]
    return {"manifest_sha256": got, "manifest_match": got == expected_manifest_sha256, "files_checked": checked,
            "mismatches": mismatches, "writable_entries": len(writable), "n_bundles": len(m["runs"]),
            "ok": got == expected_manifest_sha256 and not mismatches and not writable}


# ------------------------------------------------------------------------------- unchanged-metrics check
def _norm(x):
    return json.loads(json.dumps(x, default=str))


def _is_book_path(path) -> bool:
    return any(len(path) == len(p) and all(a == "*" or a == b for a, b in zip(p, path)) for p in BOOK_KEY_PATHS)


def json_diff(a, b, path=(), skip=_is_book_path) -> list:
    """Paths where two JSON-like objects differ; paths accepted by ``skip`` are ignored."""
    if skip(path):
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        out = [path + (k,) for k in set(a) ^ set(b) if not skip(path + (k,))]
        for k in set(a) & set(b):
            out += json_diff(a[k], b[k], path + (k,), skip)
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in json_diff(x, y, path + (i,), skip)]
    same = a == b or (isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
    return [] if same else [path]


def unchanged_check(bundle: Bundle, bootstrap_B: int = B, bootstrap_seed: int = SEED) -> list:
    """Re-run ``evaluation.evaluate`` on the saved scores; return every non-book path that differs from metrics.json."""
    recomputed = _norm(EV.evaluate(bundle.protocol, bundle.table, bootstrap_B=bootstrap_B, bootstrap_seed=bootstrap_seed))
    recomputed["threshold_diagnostics"] = bundle.metrics["threshold_diagnostics"]      # written by the runner, not evaluate
    return ["/".join(map(str, p)) for p in json_diff(recomputed, bundle.metrics)]


# ---------------------------------------------------------------------------------- descriptive metrics
def book_false_alarms(table, subset: str = "eval") -> dict:
    """Corrected per-narrator/book M-AILABS false alarms (aligned >= 0) per unit, with counts; no file names."""
    out = {}
    for unit in sorted(set(table["group"])):
        sub = table[(table["group"] == unit) & (table["subset"] == subset)]
        ma = sub[(sub["dataset"] == "M-AILABS") & (sub["label_binary"] == 0)]
        if len(ma):
            out[unit] = {f"{s} / {b}": M.rate((g["aligned"] >= 0).sum(), len(g))
                         for (s, b), g in ma.groupby([ma["speaker_id"], ma["source_group_id"].map(EV.book_of)])}
    return out


def real_recall(table) -> dict:
    """Real recall at the fixed threshold (aligned < 0), contract section 12 row of 2026-12-21; descriptive only."""
    units = {}
    for unit in sorted(set(table["group"])):
        sub = table[table["group"] == unit]
        ev = sub[(sub["subset"] == "eval") & (sub["label_binary"] == 0)]
        entry = {"all": M.rate((ev["aligned"] < 0).sum(), len(ev)),
                 "by_dataset": {d: M.rate((g["aligned"] < 0).sum(), len(g)) for d, g in ev.groupby("dataset")}}
        aux = sub[(sub["subset"] == "mailabs") & (sub["label_binary"] == 0)]
        if len(aux):
            entry["auxiliary_mailabs"] = M.rate((aux["aligned"] < 0).sum(), len(aux))
        units[unit] = entry
    vals = [u["all"]["rate"] for u in units.values()]
    mean = float(np.mean(vals)) if vals and all(v is not None for v in vals) else None
    return {"units": units, "equal_weight_mean_over_units": mean}


def m3_degeneracy(table, records) -> dict:
    """Technical degeneracy criteria D1-D4 and the held-out Real minimum (contract section 12, 2026-12-21).

    Uses no label, EER, AUC, miss or false-alarm value: only score finiteness, ties, spread and fit records.
    """
    rec = {(r["group"], r["task"]): r for r in records}
    ev = table[table["subset"] == "eval"]
    tasks = []
    for (g, k), s in ev.groupby(["group", "task"]):
        r = rec.get((g, k))
        raw = s["raw"].to_numpy(float)
        counts = pd.Series(raw).value_counts()
        fi = (r or {}).get("fit_info") or {}
        gamma = fi.get("gamma_value")
        flags = {
            "D1_nonfinite": bool(r is None or not np.isfinite(raw).all()
                                 or not np.isfinite(s["aligned"].to_numpy(float)).all() or not np.isfinite(float(r["tau"]))),
            "D2_constant_or_near_constant": bool(counts.size < 2 or counts.iloc[0] / len(raw) > 0.5),
            "D3_collapsed_variance": bool(np.std(raw) < 1e-9 or r is None or r.get("iqr") is None
                                          or not float(r["iqr"]) >= 1e-9),
            "D4_failed_fit": bool(r is None or not fi or not (fi.get("n_support_vectors") or 0) > 0
                                  or gamma is None or not np.isfinite(float(gamma)) or not float(gamma) > 0),
            "too_few_heldout_real": bool(r is None or (r.get("n_oof_real") or 0) < 20),
        }
        tasks.append({"group": g, "task": str(k), "n_eval": int(len(raw)), "n_distinct_raw": int(counts.size),
                      "max_tied_share": float(counts.iloc[0] / len(raw)), "sd_raw": float(np.std(raw)),
                      "iqr_real_oof": None if r is None else r.get("iqr"),
                      "n_oof_real": None if r is None else r.get("n_oof_real"),
                      "n_oof_fake": None if r is None else r.get("n_oof_fake"),
                      "n_train_real": None if r is None else r.get("n_train_real"),
                      "n_fit_final": None if r is None else r.get("n_fit_final"),
                      "gamma_value": gamma, "n_support_vectors": fi.get("n_support_vectors"),
                      "n_features": fi.get("n_features"), **flags})
    names = ("D1_nonfinite", "D2_constant_or_near_constant", "D3_collapsed_variance", "D4_failed_fit",
             "too_few_heldout_real")
    return {"n_tasks": len(tasks), "n_records": len(records), "flagged": {n: sum(t[n] for t in tasks) for n in names},
            "degenerate": any(t[n] for t in tasks for n in names), "tasks": tasks}


# ------------------------------------------------------------------------------------ paired comparisons
def interval_row(r: dict, new: str, ref: str, cls: str, rule: str | None = None, unit: str | None = None) -> dict:
    """One reported interval from a ``paired_table_bootstrap`` result: the endpoint, or one unit of it."""
    if unit is None:
        e_new, e_ref, d = r["endpoint_new"], r["endpoint_ref"], r["delta"]
        lo, hi, st, nv, ni = r["ci_low"], r["ci_high"], r["ci_status"], r["n_valid"], r["n_invalid"]
        cell, n_units = r["protocol"], len(r["units"])
    else:
        u = r["per_unit"][unit]
        e_new, e_ref, d = u["eer_new"], u["eer_ref"], u["delta"]
        lo, hi, st, nv, ni = u["ci_low"], u["ci_high"], u["ci_status"], u["n_valid"], u["n_invalid"]
        cell, n_units = f"{r['protocol']} {unit}", 1
    row = {"class": cls, "new": new, "ref": ref, "cell": cell, "score": r["score"], "seed": r["seed"], "B": r["B"],
           "n_units": n_units, "n_components": r["n_components"], "eer_new": e_new, "eer_ref": e_ref,
           "delta_pp": 100 * d, "relative_change_pct": 100 * d / e_ref if e_ref else None,
           "ci_low_pp": None if lo is None else 100 * lo, "ci_high_pp": None if hi is None else 100 * hi,
           "n_valid": nv, "n_invalid": ni, "ci_status": st}
    if rule is not None:
        row["decision"] = M.read_delta_ci(lo, hi, two_sided=rule == "two-sided")
        row["decision_rule"] = rule
    return row


def paired(bundles, new: str, ref: str, protocol: str, score: str = "aligned", seed: int = SEED, B_: int = B) -> dict:
    return EV.paired_table_bootstrap(bundles[new, protocol].table, bundles[ref, protocol].table, protocol,
                                     score=score, B=B_, seed=seed)


def run_comparison_plan(bundles, B_: int = B, seed: int = SEED, robustness_seeds=ROBUSTNESS_SEEDS, progress=None) -> dict:
    """All comparisons of the frozen S3.04 plan. Decisions are attached to the registered P1a rows only."""
    say = progress or (lambda *_: None)
    res = {"registered": {}, "sensitivity_iqr": {}, "seed_robustness": {}, "descriptive": [], "exploratory": [],
           "per_unit_descriptive": [], "limitation": LIMITATION}
    calls = 0
    for h, (new, ref, rule) in REGISTERED.items():
        r = paired(bundles, new, ref, "p1a", seed=seed, B_=B_); calls += 1
        res["registered"][h] = {**interval_row(r, new, ref, "registered, confirmatory", rule), "per_codec": r["per_unit"]}
        s = paired(bundles, new, ref, "p1a", score="aligned_iqr", seed=seed, B_=B_); calls += 1
        res["sensitivity_iqr"][h] = {**interval_row(s, new, ref, "registered sensitivity (IQR alignment)", rule),
                                     "per_codec": s["per_unit"]}
        res["seed_robustness"][h] = []
        for sd in robustness_seeds:
            q = paired(bundles, new, ref, "p1a", seed=sd, B_=B_); calls += 1
            res["seed_robustness"][h].append(interval_row(q, new, ref, "descriptive robustness (seed)", rule))
        say(f"{h} done")
    for (new, ref), protos in DESCRIPTIVE:
        for p in protos:
            r = paired(bundles, new, ref, p, seed=seed, B_=B_); calls += 1
            if p == "p2":
                for d in P2_DIRECTIONS:
                    res["descriptive"].append(interval_row(r, new, ref, "descriptive (contract 9.1)", unit=d))
                res["per_unit_descriptive"].append({**interval_row(r, new, ref, "descriptive: P2 two-direction mean"),
                                                    "cell": "p2 mean of both directions"})
            else:
                res["descriptive"].append(interval_row(r, new, ref, "descriptive (contract 9.1)"))
                res["per_unit_descriptive"] += [{"new": new, "ref": ref, "cell": f"{p} {u}", **v}
                                                for u, v in r["per_unit"].items()]
        say(f"descriptive {new}-{ref} done")
    for (new, ref), protos in EXPLORATORY:
        for p in protos:
            r = paired(bundles, new, ref, p, seed=seed, B_=B_); calls += 1
            res["exploratory"].append(interval_row(r, new, ref, "exploratory, post hoc (chosen after S3.03 point estimates)"))
            res["per_unit_descriptive"] += [{"new": new, "ref": ref, "cell": f"{p} {u}", "exploratory": True, **v}
                                            for u, v in r["per_unit"].items()]
        say(f"exploratory {new}-{ref} done")
    n_per_codec = sum(len(res[k][h]["per_codec"]) for k in ("registered", "sensitivity_iqr") for h in REGISTERED)
    res["counts"] = {"bootstrap_calls": calls,
                     "reported_endpoint_intervals": len(res["registered"]) + len(res["sensitivity_iqr"])
                     + len(res["descriptive"]) + len(res["exploratory"]),
                     "seed_robustness_intervals": sum(len(v) for v in res["seed_robustness"].values()),
                     "per_unit_and_p2_mean_intervals": len(res["per_unit_descriptive"]) + n_per_codec}
    return res


def comparison_key_numbers(res: dict) -> dict:
    """The registered numbers a reproduction must match exactly (endpoints, delta, CI, counts, decision)."""
    keys = ("eer_new", "eer_ref", "delta_pp", "ci_low_pp", "ci_high_pp", "n_valid", "n_invalid", "ci_status", "decision")
    return {f"{k}/{h}": {f: res[k][h][f] for f in keys} for k in ("registered", "sensitivity_iqr") for h in REGISTERED}


def heterogeneity(res: dict, pairs=(("M2", "M0"), ("M1", "M0"), ("M3", "M2"), ("M1", "M2"), ("M1", "M4"))) -> pd.DataFrame:
    """Per-unit sign and size of each paired difference against the sign of its protocol endpoint (verified observation).

    ``side``: below / above 0 when the unit CI excludes 0, else ``includes 0``. ``reversal`` is True when the unit
    CI lies entirely on the opposite side of 0 from the endpoint difference.
    """
    endpoint = {}
    for h, (new, ref, _) in REGISTERED.items():
        endpoint[new, ref, "p1a"] = res["registered"][h]["delta_pp"]
    for row in res["descriptive"] + res["exploratory"]:
        endpoint[row["new"], row["ref"], row["cell"].split(" ")[0]] = row["delta_pp"]
    units = [{"new": new, "ref": ref, "cell": f"p1a {u}", **v}
             for h, (new, ref, _) in REGISTERED.items() for u, v in res["registered"][h]["per_codec"].items()]
    units += [u for u in res["per_unit_descriptive"] if "delta_pp" not in u]
    rows = []
    for u in units:
        if (u["new"], u["ref"]) not in pairs:
            continue
        proto, unit = u["cell"].split(" ", 1)
        if proto == "p2":
            continue
        lo, hi = u["ci_low"], u["ci_high"]
        side = "undefined" if lo is None else "below 0" if hi < 0 else "above 0" if lo > 0 else "includes 0"
        e = endpoint.get((u["new"], u["ref"], proto))
        reversal = e is not None and ((e < 0 and side == "above 0") or (e > 0 and side == "below 0"))
        rows.append({"comparison": f"{u['new']} - {u['ref']}", "protocol": proto, "unit": unit,
                     "endpoint_delta_pp": e, "unit_delta_pp": 100 * u["delta"],
                     "ci_low_pp": None if lo is None else 100 * lo, "ci_high_pp": None if hi is None else 100 * hi,
                     "side": side, "reversal": bool(reversal), "n_real": u["n_real"], "n_fake": u["n_fake"],
                     "exploratory": bool(u.get("exploratory")) or (u["new"], u["ref"]) in (("M1", "M2"), ("M1", "M4"))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- error-analysis helpers
def endpoint_table(bundles, models=MODELS) -> pd.DataFrame:
    """Stored endpoints per model and cell: aligned, IQR-sensitivity and ASVspoof5 + CodecFake-only (fractions)."""
    rows = []
    for m in models:
        for p in ("p0cv", "p1a", "p1b"):
            s = bundles[m, p].metrics["summary"]
            k = EV.ENDPOINT_KEY[p]
            rows.append({"model": m, "cell": p, "eer": s[k]["value"], "eer_iqr": s[k + "_iqr_sensitivity"]["value"],
                         "eer_core_only": s[k + "_asvspoof5_codecfake_only"]["value"]})
        for d in P2_DIRECTIONS:
            u = bundles[m, "p2"].metrics["units"][d]
            rows.append({"model": m, "cell": f"p2 {d}", "eer": u["eer"]["value"],
                         "eer_iqr": u["eer_iqr_sensitivity"]["value"], "eer_core_only": u["eer_asvspoof5_codecfake_only"]["value"]})
    return pd.DataFrame(rows)


def ranks(endpoints: pd.DataFrame) -> dict:
    """Model order per cell by endpoint EER (lower first). Descriptive; not a model selection."""
    return {c: list(g.sort_values("eer")["model"]) for c, g in endpoints.groupby("cell", sort=False)}


def m3_record_audit(bundle: Bundle) -> dict:
    """Audit of the saved M3 records and scores: alignment arithmetic, threshold provenance, Real-only counts, gamma."""
    rec = {r["task"]: r for r in bundle.thresholds}
    t = bundle.table
    tau = t["task"].map({k: r["tau"] for k, r in rec.items()}).to_numpy(float)
    fi = pd.DataFrame([r["fit_info"] for r in bundle.thresholds])
    R = pd.DataFrame(bundle.thresholds)
    return {"tasks": len(rec),
            "max_abs_aligned_minus_raw_minus_tau": float(np.max(np.abs(t["aligned"].to_numpy(float) - (t["raw"].to_numpy(float) - tau)))),
            "tau_above_every_dataset_oof_real_median": all(
                r["tau"] > max(v["median"] for v in r["oof_real_stats_by_dataset"].values()) for r in rec.values()),
            "n_oof_fake_all_zero": bool((R["n_oof_fake"] == 0).all()),
            "fit_counts_consistent": bool(((R["n_fit_final"] == R["n_train_real"]) & (R["n_train_real"] == R["n_oof_real"])).all()),
            "n_train_real_range": [int(R["n_train_real"].min()), int(R["n_train_real"].max())],
            "gamma_times_n_features_range": [float((fi["gamma_value"] * fi["n_features"]).min()),
                                             float((fi["gamma_value"] * fi["n_features"]).max())],
            "support_vector_fraction_range": [float((fi["n_support_vectors"] / R["n_fit_final"]).min()),
                                              float((fi["n_support_vectors"] / R["n_fit_final"]).max())],
            "chosen_params": sorted({json.dumps(p, sort_keys=True) for p in R["chosen_params"]})}


def score_quantiles(table, col: str = "aligned", by=("group", "subset", "dataset", "label_binary")) -> pd.DataFrame:
    """Aggregate score distribution (n and quantiles) per cell; no per-clip values leave this function."""
    q = table.groupby(list(by))[col].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    return q.rename(columns={"10%": "q10", "25%": "q25", "50%": "median", "75%": "q75", "90%": "q90"}).reset_index()


def error_overlap(table_a, table_b) -> pd.DataFrame:
    """Per unit: joint fixed-threshold errors of two models on the same clips, and the Spearman correlation of their
    aligned scores (Real and Fake separately). Describes error patterns that may be complementary; counts only, no
fusion and no new score."""
    m = EV.match_tables(table_a, table_b, table_a["protocol"].iloc[0])
    m = m[m["subset"] == "eval"]
    rows = []
    for unit, g in m.groupby("group"):
        for y, err in ((1, lambda s: s < 0), (0, lambda s: s >= 0)):
            s = g[g["label_binary"] == y]
            ea, eb = err(s["aligned_new"]), err(s["aligned_ref"])
            rho = spearmanr(s["aligned_new"], s["aligned_ref"]).statistic if len(s) > 2 else None
            rows.append({"unit": unit, "label": "Fake" if y else "Real", "n": int(len(s)),
                         "error": "missed" if y else "flagged", "both": int((ea & eb).sum()), "only_a": int((ea & ~eb).sum()),
                         "only_b": int((~ea & eb).sum()), "neither": int((~ea & ~eb).sum()), "spearman_scores": rho})
    return pd.DataFrame(rows)


def eer_point_offset(y, s) -> float | None:
    """Aligned score where miss and false-alarm rates cross on this evaluation set. Descriptive error analysis only
    (contract section 6.2): it is never used as a threshold, for a decision or for any reported endpoint."""
    y, s = np.asarray(y), np.asarray(s, float)
    if y.min() == y.max():
        return None
    cand = np.unique(s)
    miss = np.array([(s[y == 1] < t).mean() for t in cand])
    fa = np.array([(s[y == 0] >= t).mean() for t in cand])
    return float(cand[np.argmin(np.abs(miss - fa))])


def transfer_summary(table) -> pd.DataFrame:
    """P2 per direction: EER, fixed-threshold miss and false-alarm rates, Real recall, auxiliary M-AILABS false alarms,
    target score medians relative to the transferred threshold 0, and the descriptive EER-point offset."""
    rows = []
    for d in sorted(set(table["group"])):
        ev = table[(table["group"] == d) & (table["subset"] == "eval")]
        aux = table[(table["group"] == d) & (table["subset"] == "mailabs")]
        y, a = ev["label_binary"].to_numpy(), ev["aligned"].to_numpy(float)
        rows.append({"direction": d, "eer": M.eer_metric(y, a).value,
                     "miss": M.rate((a[y == 1] < 0).sum(), (y == 1).sum()),
                     "false_alarm": M.rate((a[y == 0] >= 0).sum(), (y == 0).sum()),
                     "real_recall": M.rate((a[y == 0] < 0).sum(), (y == 0).sum()),
                     "mailabs_false_alarm": M.rate((aux["aligned"] >= 0).sum(), len(aux)),
                     "median_target_real": float(np.median(a[y == 0])), "median_target_fake": float(np.median(a[y == 1])),
                     "median_mailabs": float(np.median(aux["aligned"])) if len(aux) else None,
                     "eer_point_offset_descriptive": eer_point_offset(y, a)})
    return pd.DataFrame(rows)


def components_per_unit(table) -> pd.DataFrame:
    """Grouped-dependency counts: clips and unique components per unit and dataset (evaluation rows)."""
    ev = table[table["subset"] == "eval"]
    return (ev.groupby(["group", "dataset"]).agg(clips=("uid", "size"), components=("component", "nunique"),
                                                 real=("label_binary", lambda v: int((v == 0).sum())),
                                                 fake=("label_binary", lambda v: int((v == 1).sum())))
            .reset_index())


# --------------------------------------------------------------- post hoc centroid diagnostic (read-only)
def load_cached_features(model_id: str, pool, data_dir, cache_dir, expected_matrix_sha256: str):
    """The verified cached feature matrix of ``model_id``. Never extracts: a missing or incomplete cache raises,
    and the matrix must hash to the value recorded in the frozen S3.03 manifest."""
    from features import EXTRACTORS, build_matrix, matrix_sha256
    from models import REGISTRY

    extractor = EXTRACTORS[REGISTRY[model_id].features]()
    stats = {}
    X = build_matrix(pool, extractor, data_dir, cache_dir, require_cached=True, stats=stats)
    if stats.get("extracted", 0) != 0:
        raise RuntimeError("feature extraction happened; the analysis must read the cache only")
    got = matrix_sha256(X)
    if got != expected_matrix_sha256:
        raise ValueError(f"cached matrix hash {got} differs from the recorded {expected_matrix_sha256}")
    return X


def centroid_diagnostics(X, pool, tasks, table, records, max_pairs: int = 200_000, seed: int = SEED) -> pd.DataFrame:
    """Post hoc, read-only: the empirical association between M3 scores and the distance to the Real-training centroid.

    Per outer task: standardise with the mean and population SD of that task's Real training rows (zero-SD columns
    left unscaled, as StandardScaler does), then report the median squared distance between Real training rows times
    the saved gamma (the typical RBF exponent), the median kernel value, the distance of evaluation clips to the
    centroid by label, and the Spearman correlation between that distance and the saved M3 raw score. Statistics only:
    no model is fitted and no new detector score is produced or evaluated.
    """
    rec = {r["task"]: r for r in records}
    rng = np.random.default_rng(seed)
    uid_pos = pd.Series(np.arange(len(pool)), index=pool["uid"].to_numpy())
    y_pool = pool["label_binary"].to_numpy()
    rows = []
    for t in tasks:
        tr = t.train[y_pool[t.train] == 0]
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        Z = (X[tr] - mu) / sd
        i = rng.integers(0, len(Z), max_pairs)
        j = rng.integers(0, len(Z), max_pairs)
        keep = i != j
        sq = ((Z[i[keep]] - Z[j[keep]]) ** 2).sum(axis=1)
        gamma = rec[t.name]["fit_info"]["gamma_value"]
        s = table[(table["task"] == t.name) & (table["subset"] == "eval")]
        pos = uid_pos.loc[s["uid"].to_numpy()].to_numpy()
        if set(pos) != set(t.eval):
            raise ValueError(f"{t.name}: score rows do not match the frozen evaluation indices")
        dist = np.sqrt((((X[pos] - mu) / sd) ** 2).sum(axis=1))
        lab = s["label_binary"].to_numpy()
        raw = s["raw"].to_numpy(float)
        row = {"task": t.name, "n_real_train": int(len(tr)), "gamma": gamma,
               "median_sq_dist_real_pairs": float(np.median(sq)), "gamma_x_median_sq": float(gamma * np.median(sq)),
               "median_kernel_real_pairs": float(np.median(np.exp(-gamma * sq))),
               "median_dist_real_train_to_centroid": float(np.median(np.sqrt((Z ** 2).sum(axis=1)))),
               "median_dist_eval_real": float(np.median(dist[lab == 0])),
               "median_dist_eval_fake": float(np.median(dist[lab == 1])) if (lab == 1).any() else None,
               "spearman_dist_vs_raw_all": float(spearmanr(dist, raw).statistic),
               "spearman_dist_vs_raw_real": float(spearmanr(dist[lab == 0], raw[lab == 0]).statistic),
               "spearman_dist_vs_raw_fake": float(spearmanr(dist[lab == 1], raw[lab == 1]).statistic)
               if (lab == 1).sum() > 2 else None}
        rows.append(row)
    return pd.DataFrame(rows)
