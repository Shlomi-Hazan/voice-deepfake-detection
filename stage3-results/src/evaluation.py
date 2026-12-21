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
ASV_SYSTEMS = tuple(f"A{i:02d}" for i in range(9, 17))
SCORE_COLUMNS = ("aligned", "aligned_iqr")          # primary, IQR sensitivity (contract section 6.2)
KEY = ["protocol", "group", "task", "subset", "uid"]
ENDPOINT_KEY = {"p0cv": "mean_pooled_eer_over_repeats", "p1a": "primary_endpoint_mean_eer_over_codecs",
                "p1b": "mean_eer_over_systems", "p2": "eer_per_direction_mean"}
EXPECTED_UNITS = {"p0cv": ("repeat0", "repeat1", "repeat2"), "p1a": CODECS, "p1b": ASV_SYSTEMS,
                  "p2": ("ASVspoof5->CodecFake", "CodecFake->ASVspoof5")}
TASKS_PER_UNIT = {"p0cv": 5, "p1a": 5, "p1b": 5, "p2": 1}
# evaluation clips per unit (contract sections 3-5): every development clip once per P0-CV repeat;
# 85 fakes of the codec + their 85 Real sources (P1a); the 255/255 target clips (P2); P1b: all 255 ASVspoof5 Real
EXPECTED_UNIT_ROWS = {"p0cv": 1260, "p1a": 170, "p2": 510}
P1B_UNIT_REAL = 255
UNRELIABLE_INVALID_FRACTION = 0.05                  # implementation choice: the contract does not define it


class IncompleteProtocol(ValueError):
    """A score table does not cover the full protocol (e.g. a partial smoke run)."""


def endpoint_rows(table, protocol: str, core_only: bool = False):
    """Rows that enter the protocol EER endpoint: evaluation rows only (never the auxiliary P2 M-AILABS set)."""
    t = table[(table["protocol"] == protocol) & (table["subset"] == "eval")]
    return t[t["dataset"].isin(CORE_DATASETS)] if core_only else t


def coverage(table, protocol: str) -> dict:
    """Is this a complete protocol result? Partial (smoke) tables are reported as such, never as results."""
    t = endpoint_rows(table, protocol)
    units = sorted(set(t["group"]))
    expected = list(EXPECTED_UNITS[protocol])
    problems = []
    missing = [u for u in expected if u not in units]
    extra = [u for u in units if u not in expected]
    if missing:
        problems.append(f"missing units: {missing}")
    if extra:
        problems.append(f"unexpected units: {extra}")
    if t.duplicated(KEY).any():
        problems.append("duplicate (protocol, group, task, subset, uid) keys")
    for u, g in t.groupby("group"):
        n_tasks = g["task"].nunique()
        if n_tasks != TASKS_PER_UNIT[protocol]:
            problems.append(f"{u}: {n_tasks} tasks, expected {TASKS_PER_UNIT[protocol]}")
        if g["uid"].duplicated().any():
            problems.append(f"{u}: a clip is evaluated twice")
        if protocol in EXPECTED_UNIT_ROWS and len(g) != EXPECTED_UNIT_ROWS[protocol]:
            problems.append(f"{u}: {len(g)} evaluation clips, expected {EXPECTED_UNIT_ROWS[protocol]}")
        if protocol == "p1b" and (g["label_binary"] == 0).sum() != P1B_UNIT_REAL:
            problems.append(f"{u}: {(g['label_binary'] == 0).sum()} Real clips, expected {P1B_UNIT_REAL}")
    if "run_label" in t.columns and set(t["run_label"]) != {"stage3"}:
        problems.append(f"run label {sorted(set(t['run_label']))}: only 'stage3' runs are protocol results")
    if protocol == "p0cv" and len({frozenset(g["uid"]) for _, g in t.groupby("group")}) > 1:
        problems.append("P0-CV repeats do not cover the same clips")
    return {"complete": not problems, "units_present": units, "units_expected": expected, "problems": problems}


def unit_eers(rows, score: str = "aligned") -> dict:
    """Pooled EER per unit (``group``) on aligned (or IQR-normalised) scores."""
    if score not in SCORE_COLUMNS:
        raise ValueError(f"score must be one of {SCORE_COLUMNS}")
    out = {}
    for u, g in rows.groupby("group"):
        s = g[score].to_numpy(dtype=float)
        out[u] = (M._undefined("IQR of the Real training scores undefined in at least one fold", g["label_binary"])
                  if np.isnan(s).any() else M.eer_metric(g["label_binary"].to_numpy(), s))
    return out
_BOOK_PREFIX = re.compile(r"^(.+?)_\d+_")


def book_of(source_group_id: str) -> str:
    """Book inferred from the M-AILABS source file name (no explicit book column exists in the pool).

    The book is the text before the first ``_<number>_``. Most names have the form
    ``<book>_<chapter>_f<frame>.wav``, but some carry extra tokens between the chapter and the frame
    (``<book>_<chapter>_<token>_<token>_f<frame>.wav``), which a fixed-suffix rule does not remove.
    A name without ``_<number>_`` is returned whole, as under the earlier rule. Used for descriptive
    per-book reporting only (post-run reporting correction, contract section 12).
    """
    name = source_group_id.split(":", 1)[-1]
    m = _BOOK_PREFIX.match(name)
    return m.group(1) if m else name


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
                "mailabs_false_alarm_by_narrator": {k: M.rate((v >= 0).sum(), len(v))
                                                    for k, v in mal.groupby("speaker_id")["aligned"]},
                "mailabs_false_alarm_by_book": {k: M.rate((v >= 0).sum(), len(v))
                                                for k, v in mal.groupby(mal["source_group_id"].map(book_of))["aligned"]},
                "threshold": "aligned 0 = threshold set on the source training data only"}
    res["coverage"] = coverage(t, protocol)
    res["summary"] = summary(t, protocol)
    return res


def summary(table, protocol: str) -> dict:
    """Protocol endpoint (equal-weight mean over units) for the primary and sensitivity scores, both
    on the full evaluation set and on ASVspoof5 + CodecFake only (competition tie-break)."""
    key = ENDPOINT_KEY[protocol]
    out = {}
    for core_only, suffix in ((False, ""), (True, "_asvspoof5_codecfake_only")):
        rows = endpoint_rows(table, protocol, core_only)
        for score, ssuf in (("aligned", ""), ("aligned_iqr", "_iqr_sensitivity")):
            out[key + ssuf + suffix] = mean_of({u: m.to_dict() for u, m in unit_eers(rows, score).items()})
    cov = coverage(table, protocol)
    out["complete_protocol"] = cov["complete"]
    if not cov["complete"]:
        out["notice"] = "PARTIAL protocol (e.g. smoke run): not a protocol result"
    if protocol == "p2":
        out["notice_p2"] = "P2 results are direction-specific; the mean over directions is descriptive only"
    return out


# ----------------------------------------------------------------------------------------
# Table-level paired component bootstrap (contract section 9.2)
# ----------------------------------------------------------------------------------------
def match_tables(new, ref, protocol: str):
    """Align two score tables on explicit composite keys and validate that they describe the same clips."""
    cols = KEY + ["label_binary", "dataset", "component"]
    a = new[new["protocol"] == protocol]
    b = ref[ref["protocol"] == protocol]
    for name, t in (("new", a), ("reference", b)):
        if t.empty:
            raise ValueError(f"{name} table has no rows for {protocol}")
        if t.duplicated(KEY).any():
            raise ValueError(f"{name} table has duplicate keys {KEY}")
    m = a.merge(b, on=KEY, how="outer", suffixes=("_new", "_ref"), indicator=True)
    if (m["_merge"] != "both").any():
        counts = m["_merge"].value_counts().to_dict()
        raise ValueError(f"tables do not contain the same keys: {counts}")
    for c in ("label_binary", "dataset", "component"):
        if not (m[f"{c}_new"] == m[f"{c}_ref"]).all():
            raise ValueError(f"matched rows disagree on {c}")
    out = m[cols[:5]].copy()
    for c in ("label_binary", "dataset", "component"):
        out[c] = m[f"{c}_new"]
    for sc in SCORE_COLUMNS:
        out[sc + "_new"], out[sc + "_ref"] = m[sc + "_new"].to_numpy(float), m[sc + "_ref"].to_numpy(float)
    return out.reset_index(drop=True)


class UniqueComponentSampler:
    """Draw unique components with replacement WITHIN each dataset, once per replicate.

    Returns a multiplicity per unique component; the same multiplicities are applied to every unit
    and to both models. Datasets and components are visited in sorted order, and each dataset uses
    one ``rng.integers(0, n, n)`` call, so on a single unit this reproduces ``metrics.ComponentResampler``.
    """

    def __init__(self, datasets, components):
        pairs = sorted(set(zip(map(str, datasets), map(str, components))))
        self.keys = pairs
        self.index = {p: i for i, p in enumerate(pairs)}
        self.blocks = []
        for ds in sorted({d for d, _ in pairs}):
            self.blocks.append(np.array([self.index[p] for p in pairs if p[0] == ds]))

    def codes(self, datasets, components) -> np.ndarray:
        return np.array([self.index[(str(d), str(c))] for d, c in zip(datasets, components)])

    def draw(self, rng) -> np.ndarray:
        mult = np.zeros(len(self.keys), dtype=np.int64)
        for block in self.blocks:
            pick = rng.integers(0, len(block), len(block))
            np.add.at(mult, block[pick], 1)
        return mult


def _ci(values, n_invalid, B):
    if len(values) < 2:
        return None, None, "undefined: fewer than 2 valid replicates"
    lo, hi = M._percentile_ci(values)
    frac = n_invalid / B
    status = "ok" if frac <= UNRELIABLE_INVALID_FRACTION else (
        f"unreliable: {n_invalid}/{B} replicates invalid (> {UNRELIABLE_INVALID_FRACTION:.0%})")
    return lo, hi, status


def paired_table_bootstrap(new, ref, protocol: str, *, score: str = "aligned", core_only: bool = False,
                           B: int = M.DEFAULT_BOOTSTRAP_B, seed: int = 20261219, require_complete: bool = True,
                           sampler_factory=UniqueComponentSampler, keep_replicates: bool = False) -> dict:
    """Delta of the protocol endpoint, EER-endpoint(new) - EER-endpoint(reference), with a 95% percentile CI.

    In each replicate the unique components are resampled within dataset ONCE; the resulting
    multiplicities are applied to every unit and to both models, then the endpoint (equal-weight
    mean over units of pooled EER) is recomputed for each model. A replicate in which any unit is
    undefined for either model is dropped from the endpoint CI and counted. Per-unit deltas get
    their own CIs over the replicates in which that unit is defined.
    """
    if score not in SCORE_COLUMNS:
        raise ValueError(f"score must be one of {SCORE_COLUMNS}")
    cov_new, cov_ref = coverage(new, protocol), coverage(ref, protocol)
    complete = cov_new["complete"] and cov_ref["complete"]
    if require_complete and not complete:
        raise IncompleteProtocol(f"not a full {protocol} protocol table: {cov_new['problems'] or cov_ref['problems']}")
    m = match_tables(new, ref, protocol)
    m = m[m["subset"] == "eval"]
    if core_only:
        m = m[m["dataset"].isin(CORE_DATASETS)]
    m = m.reset_index(drop=True)
    sampler = sampler_factory(m["dataset"], m["component"])
    code = sampler.codes(m["dataset"], m["component"])
    y = m["label_binary"].to_numpy()
    s_new, s_ref = m[score + "_new"].to_numpy(float), m[score + "_ref"].to_numpy(float)
    units = sorted(set(m["group"]))
    rows = {u: np.flatnonzero((m["group"] == u).to_numpy()) for u in units}

    def eers(weights_of_row):
        out = {}
        for u in units:
            idx = rows[u]
            rep = np.repeat(idx, weights_of_row[idx]) if weights_of_row is not None else idx
            a = M.eer_metric(y[rep], s_new[rep]) if not np.isnan(s_new[rep]).any() else M._undefined("IQR undefined")
            b = M.eer_metric(y[rep], s_ref[rep]) if not np.isnan(s_ref[rep]).any() else M._undefined("IQR undefined")
            out[u] = (a, b)
        return out

    point = eers(None)
    point_ok = all(a.defined and b.defined for a, b in point.values())
    result = {"protocol": protocol, "score": score, "core_only": core_only, "B": B, "seed": seed,
              "units": units, "scope": "complete protocol" if complete else "PARTIAL protocol: not a protocol result",
              "endpoint": ENDPOINT_KEY[protocol], "endpoint_is_descriptive": protocol == "p2",
              "resampling": "unique components within dataset, once per replicate, shared by all units and both models",
              "n_components": len(sampler.keys)}
    if not point_ok:
        why = [f"{u}: {a.reason or b.reason}" for u, (a, b) in point.items() if not (a.defined and b.defined)]
        result.update({"delta": None, "ci_low": None, "ci_high": None, "ci_status": f"undefined: {why}",
                       "n_valid": 0, "n_invalid": 0, "per_unit": {}})
        return result
    end_new = float(np.mean([point[u][0].value for u in units]))
    end_ref = float(np.mean([point[u][1].value for u in units]))
    rng = np.random.default_rng(seed)
    deltas, invalid = [], 0
    unit_deltas = {u: [] for u in units}
    unit_invalid = {u: 0 for u in units}
    for _ in range(B):
        w = sampler.draw(rng)[code]
        rep = eers(w)
        ok = True
        for u, (a, b) in rep.items():
            if a.defined and b.defined:
                unit_deltas[u].append(a.value - b.value)
            else:
                unit_invalid[u] += 1
                ok = False
        if ok:
            deltas.append(np.mean([rep[u][0].value for u in units]) - np.mean([rep[u][1].value for u in units]))
        else:
            invalid += 1
    lo, hi, status = _ci(deltas, invalid, B)
    per_unit = {}
    for u in units:
        ulo, uhi, ust = _ci(unit_deltas[u], unit_invalid[u], B)
        per_unit[u] = {"eer_new": point[u][0].value, "eer_ref": point[u][1].value,
                       "delta": point[u][0].value - point[u][1].value, "ci_low": ulo, "ci_high": uhi,
                       "ci_status": ust, "n_valid": len(unit_deltas[u]), "n_invalid": unit_invalid[u],
                       "n_real": point[u][0].n_real, "n_fake": point[u][0].n_fake}
    result.update({"endpoint_new": end_new, "endpoint_ref": end_ref, "delta": end_new - end_ref,
                   "ci_low": lo, "ci_high": hi, "ci_status": status, "n_valid": len(deltas), "n_invalid": invalid,
                   "per_unit": per_unit})
    if keep_replicates:
        result["replicates"] = {"delta": deltas, "per_unit": unit_deltas}
    return result
