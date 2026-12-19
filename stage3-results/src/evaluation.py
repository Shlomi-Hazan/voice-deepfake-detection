"""Protocol-level evaluation of a score table (Evaluation Contract v1.0 section 6, Appendix C).

Input: a pandas DataFrame with one row per scored clip. Required columns:
  protocol, group, task, subset ("eval" or "mailabs"), uid, dataset, label_binary, generator,
  speaker_id, source_group_id, component, raw, aligned, aligned_iqr
where ``aligned = raw - tau_fold`` and ``aligned_iqr = aligned / IQR_fold`` (NaN where the IQR of
the fold's Real training scores was undefined). ``group`` is the unit the contract pools over:
``repeatR`` (P0-CV), the held-out codec (P1a), the held-out system (P1b), or the direction (P2).

Every threshold-dependent rate is measured at the aligned threshold 0. Undefined metrics are
reported with their reason and are never replaced by a number (see metrics.py).
"""
from __future__ import annotations

import re

import numpy as np

import metrics as M

CORE_DATASETS = ("ASVspoof5", "CodecFake")
CODECS = ("dac", "funcodec", "speech_tokenizer")
_BOOK_SUFFIX = re.compile(r"_\d+_f\d+\.wav$")


def book_of(source_group_id: str) -> str:
    """Book inferred from the M-AILABS source file name (no explicit book column exists in the pool)."""
    name = source_group_id.split(":", 1)[-1]
    return _BOOK_SUFFIX.sub("", name)


def _eer_iqr(y, a_iqr) -> M.Metric:
    if np.isnan(a_iqr).any():
        return M._undefined("IQR of the Real training scores undefined in at least one fold", y)
    return M.eer_metric(y, a_iqr)


def mean_of(metric_dicts: dict) -> dict:
    """Equal-weight mean over units; undefined unless every unit is defined (no silent dropping)."""
    values = {k: v["value"] for k, v in metric_dicts.items()}
    missing = [k for k, v in values.items() if v is None]
    if not values or missing:
        return {"value": None, "undefined_reason": f"undefined units: {missing or 'none given'}", "units": list(values)}
    return {"value": float(np.mean(list(values.values()))), "undefined_reason": None, "units": list(values),
            "sd": float(np.std(list(values.values()), ddof=1)) if len(values) > 1 else None}


def appendix_c_metrics(sub) -> dict:
    """Appendix C section C.2 metrics, every rate with its counts, at the aligned threshold 0."""
    out = {}
    cf = sub[sub["dataset"] == "CodecFake"]
    if len(cf):
        real = cf[cf["label_binary"] == 0].set_index("source_group_id")["aligned"]
        fake = cf[cf["label_binary"] == 1].set_index("source_group_id")["aligned"]
        pairs = real.to_frame("real").join(fake.to_frame("fake"), how="inner")
        n = len(pairs)
        out["codecfake_pairs_same_decision"] = M.rate(((pairs["real"] >= 0) == (pairs["fake"] >= 0)).sum(), n)
        out["codecfake_pairs_fake_scores_above_real"] = M.rate((pairs["fake"] > pairs["real"]).sum(), n)
        out["codecfake_fakes_missed"] = M.rate((fake < 0).sum(), len(fake))
        out["codecfake_real_flagged"] = M.rate((real >= 0).sum(), len(real))
        gen = cf[cf["label_binary"] == 1].groupby("generator")["aligned"]
        out["codecfake_fakes_missed_per_codec"] = {g: M.rate((v < 0).sum(), len(v)) for g, v in gen}
    else:
        out["codecfake"] = {"undefined_reason": "no CodecFake clips in this evaluation set"}
    fakes = sub[sub["label_binary"] == 1]
    for g in ("A12", "A16"):
        v = fakes.loc[fakes["generator"] == g, "aligned"]
        out[f"{g}_fakes_missed"] = M.rate((v < 0).sum(), len(v))
    ma = sub[(sub["dataset"] == "M-AILABS") & (sub["label_binary"] == 0)]
    by = {}
    for (spk, book), g in ma.groupby([ma["speaker_id"], ma["source_group_id"].map(book_of)]):
        by[f"{spk} / {book}"] = M.rate((g["aligned"] >= 0).sum(), len(g))
    out["mailabs_real_flagged_per_narrator_book"] = by
    return out


def clip_level_metrics(sub) -> dict:
    """Section 6.1 metrics for one pooled evaluation set."""
    y = sub["label_binary"].to_numpy()
    a, ai = sub["aligned"].to_numpy(), sub["aligned_iqr"].to_numpy()
    core = sub["dataset"].isin(CORE_DATASETS).to_numpy()
    fakes = sub[sub["label_binary"] == 1]
    ma = sub[(sub["dataset"] == "M-AILABS") & (sub["label_binary"] == 0)]
    return {
        "n": {"clips": int(len(sub)), "real": int((y == 0).sum()), "fake": int((y == 1).sum())},
        "eer": M.eer_metric(y, a).to_dict(),
        "eer_iqr_sensitivity": _eer_iqr(y, ai).to_dict(),
        "roc_auc_secondary": M.auc_metric(y, a).to_dict(),
        "eer_asvspoof5_codecfake_only": M.eer_metric(y[core], a[core]).to_dict(),
        "eer_by_dataset": {ds: M.eer_metric(y[(sub["dataset"] == ds).to_numpy()],
                                            a[(sub["dataset"] == ds).to_numpy()]).to_dict()
                           for ds in sorted(set(sub["dataset"]))},
        "miss_rate_by_generator": {g: M.rate((v < 0).sum(), len(v)) for g, v in fakes.groupby("generator")["aligned"]},
        "mailabs_false_alarm_by_narrator": {k: M.rate((v >= 0).sum(), len(v)) for k, v in ma.groupby("speaker_id")["aligned"]},
        "mailabs_false_alarm_by_book": {k: M.rate((v >= 0).sum(), len(v))
                                        for k, v in ma.groupby(ma["source_group_id"].map(book_of))["aligned"]},
        "error_balance": M.dominant_error(y, a),
        "appendix_c": appendix_c_metrics(sub),
    }


def _units(t, key):
    for unit in sorted(set(t[key])):
        yield unit, t[(t[key] == unit) & (t["subset"] == "eval")]


def evaluate(protocol: str, table, *, bootstrap_B: int = 0, bootstrap_seed: int = 0) -> dict:
    """Protocol-specific pooled EER and per-system metrics (contract sections 3-5)."""
    t = table[table["protocol"] == protocol]
    if t.empty:
        raise ValueError(f"no rows for protocol {protocol}")
    res = {"protocol": protocol, "units": {}}
    for unit, sub in _units(t, "group"):
        res["units"][unit] = clip_level_metrics(sub)
        if protocol == "p0cv":
            folds = {task: M.eer_metric(g["label_binary"].to_numpy(), g["aligned"].to_numpy())
                     for task, g in sub.groupby("task")}
            ok = [m.value for m in folds.values() if m.defined]
            res["units"][unit]["per_fold_eer_sensitivity"] = {
                "folds": {k: m.to_dict() for k, m in folds.items()},
                "n_defined": len(ok), "n_folds": len(folds),
                "mean": float(np.mean(ok)) if ok else None,
                "sd": float(np.std(ok, ddof=1)) if len(ok) > 1 else None}
        if protocol == "p1b" and bootstrap_B > 0:
            res["units"][unit]["eer_bootstrap_ci"] = M.bootstrap_eer_ci(
                sub["label_binary"].to_numpy(), sub["aligned"].to_numpy(), sub["component"].to_numpy(),
                sub["dataset"].to_numpy(), bootstrap_B, bootstrap_seed)
        if protocol == "p2":
            y, a = sub["label_binary"].to_numpy(), sub["aligned"].to_numpy()
            mal = t[(t["group"] == unit) & (t["subset"] == "mailabs")]
            res["units"][unit]["fixed_threshold_transfer"] = {
                "miss_rate": M.miss_rate(y, a), "false_alarm_rate": M.false_alarm_rate(y, a),
                "mailabs_false_alarm_rate": M.false_alarm_rate(mal["label_binary"].to_numpy(), mal["aligned"].to_numpy()),
                "threshold": "aligned 0 = threshold set on the source training data only"}
    eers = {u: v["eer"] for u, v in res["units"].items()}
    eers_iqr = {u: v["eer_iqr_sensitivity"] for u, v in res["units"].items()}
    key = {"p0cv": "mean_pooled_eer_over_repeats", "p1a": "primary_endpoint_mean_eer_over_codecs",
           "p1b": "mean_eer_over_systems", "p2": "eer_per_direction_mean"}[protocol]
    res["summary"] = {key: mean_of(eers), key + "_iqr_sensitivity": mean_of(eers_iqr)}
    return res
