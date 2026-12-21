"""Metric primitives of Evaluation Contract v1.0 (sections 6 and 9.2).

Conventions (project-wide): label 1 = Fake, 0 = Real, a HIGHER score means MORE LIKELY FAKE.
A clip is "flagged Fake" when its aligned score is >= 0 (``aligned = score - tau``, tau from the
training data of the same outer fold only); a Fake is "missed" when its aligned score is < 0.

Undefined metrics are explicit. A function never returns a number in place of an undefined metric:
it returns ``Metric(value=None, reason=...)`` (or raises ``Undefined`` for thresholds), covering
empty input, a missing class (for example a Real-only subset), non-finite scores and constant
scores. The EER itself is the one shared implementation in ``eer.py``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

from eer import equal_error_rate

DEFAULT_BOOTSTRAP_B = 2000          # contract section 9.2
CI_LEVEL = 95.0
REAL_QUANTILE = 0.95                # contract section 6.2 (OC-Pure target false-alarm rate 5%)


class Undefined(ValueError):
    """A metric or threshold is undefined for the given data (reason in the message)."""


@dataclass(frozen=True)
class Metric:
    value: float | None
    reason: str | None = None
    n_real: int = 0
    n_fake: int = 0

    @property
    def defined(self) -> bool:
        return self.value is not None

    def to_dict(self) -> dict:
        return {"value": self.value, "undefined_reason": self.reason, "n_real": self.n_real, "n_fake": self.n_fake}


def _undefined(reason, y=None) -> Metric:
    y = np.asarray([] if y is None else y)
    return Metric(None, reason, int((y == 0).sum()), int((y == 1).sum()))


def _check(y, s):
    """Return a reason string if (y, s) cannot define a ranking metric, else None."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or y.size != s.size:
        return "labels and scores must be equal-length 1D arrays"
    if y.size == 0:
        return "empty input"
    if not np.all(np.isfinite(s)):
        return "non-finite scores"
    n_real, n_fake = int((y == 0).sum()), int((y == 1).sum())
    if n_real + n_fake != y.size:
        return "labels must be 0 or 1"
    if n_real == 0:
        return "no Real clips (one-class subset)"
    if n_fake == 0:
        return "no Fake clips (one-class subset)"
    if np.unique(s).size < 2:
        return "degenerate scores (all identical)"
    return None


def eer_metric(y, s) -> Metric:
    reason = _check(y, s)
    if reason:
        return _undefined(reason, y)
    try:
        value = equal_error_rate(y, s)
    except RuntimeError as exc:                       # crossing not unique
        return _undefined(str(exc), y)
    y = np.asarray(y)
    return Metric(float(value), None, int((y == 0).sum()), int((y == 1).sum()))


def auc_metric(y, s) -> Metric:
    reason = _check(y, s)
    if reason:
        return _undefined(reason, y)
    y = np.asarray(y)
    return Metric(float(roc_auc_score(y, s)), None, int((y == 0).sum()), int((y == 1).sum()))


def rate(k, n) -> dict:
    """A count-based rate that always shows its counts; undefined (None) when n == 0."""
    k, n = int(k), int(n)
    return {"k": k, "n": n, "rate": (k / n) if n else None, "undefined_reason": None if n else "no clips"}


# ----------------------------------------------------------------------------------------
# Thresholds (training data of the same outer fold only)
# ----------------------------------------------------------------------------------------
def eer_point_threshold(y, s) -> float:
    """Score threshold at the ROC point where FPR is closest to FNR (inner-CV OOF scores of a binary model).

    A clip is flagged Fake when score >= threshold. Same operating-point rule as the Stage 1
    error analysis. Raises Undefined for a missing class, non-finite or constant scores.
    """
    reason = _check(y, s)
    if reason:
        raise Undefined(f"EER-point threshold undefined: {reason}")
    fpr, tpr, thr = roc_curve(np.asarray(y), np.asarray(s, dtype=float), drop_intermediate=False)
    ok = np.isfinite(thr)
    gap = np.abs(fpr - (1.0 - tpr))
    gap[~ok] = np.inf
    return float(thr[int(np.argmin(gap))])


def real_quantile_min_count(q=REAL_QUANTILE) -> int:
    """Fewest Real scores for which the q-quantile is not an extrapolated endpoint: ceil(1 / (1 - q)) = 20 at q = 0.95."""
    return math.ceil(1.0 / (1.0 - q))


def real_quantile_threshold(real_scores, q=REAL_QUANTILE) -> float:
    """Real-only rule (OC-Pure): the q-quantile of held-out Real spoof scores (``np.quantile``, method "linear")."""
    s = np.asarray(real_scores, dtype=float)
    need = real_quantile_min_count(q)
    if s.size < need:
        raise Undefined(f"Real quantile threshold undefined: {s.size} Real scores < {need} needed for q={q}")
    if not np.all(np.isfinite(s)):
        raise Undefined("Real quantile threshold undefined: non-finite scores")
    if np.unique(s).size < 2:
        raise Undefined("Real quantile threshold undefined: degenerate Real scores")
    return float(np.quantile(s, q, method="linear"))


def real_iqr(real_scores) -> float:
    """Inter-quartile range of Real scores; Undefined when it is not positive (no division by zero)."""
    s = np.asarray(real_scores, dtype=float)
    if s.size < 4 or not np.all(np.isfinite(s)):
        raise Undefined("IQR undefined: too few or non-finite Real scores")
    value = float(np.percentile(s, 75) - np.percentile(s, 25))
    if not value > 0:
        raise Undefined("IQR undefined: Real scores have zero spread")
    return value


def align(raw, tau, iqr=None):
    """aligned = raw - tau;  with iqr: (raw - tau) / iqr (sensitivity analysis)."""
    out = np.asarray(raw, dtype=float) - float(tau)
    return out / float(iqr) if iqr is not None else out


# ----------------------------------------------------------------------------------------
# Decision-level rates (always at the aligned threshold 0, never fitted on evaluation data)
# ----------------------------------------------------------------------------------------
def miss_rate(y, aligned) -> dict:
    y, a = np.asarray(y), np.asarray(aligned, dtype=float)
    fake = y == 1
    return rate((a[fake] < 0).sum(), fake.sum())


def false_alarm_rate(y, aligned) -> dict:
    y, a = np.asarray(y), np.asarray(aligned, dtype=float)
    real = y == 0
    return rate((a[real] >= 0).sum(), real.sum())


def dominant_error(y, aligned) -> dict:
    miss, fa = miss_rate(y, aligned), false_alarm_rate(y, aligned)
    if miss["rate"] is None or fa["rate"] is None:
        return {"miss": miss, "false_alarm": fa, "dominant": None, "undefined_reason": "a class is missing"}
    if math.isclose(miss["rate"], fa["rate"], abs_tol=1e-12):
        dominant = "balanced"
    else:
        dominant = "miss" if miss["rate"] > fa["rate"] else "false_alarm"
    return {"miss": miss, "false_alarm": fa, "dominant": dominant, "undefined_reason": None}


# ----------------------------------------------------------------------------------------
# Paired component-level bootstrap (contract section 9.2)
# ----------------------------------------------------------------------------------------
class ComponentResampler:
    """Resample components with replacement WITHIN each dataset (clips of a component stay together)."""

    def __init__(self, components, datasets):
        components, datasets = np.asarray(components), np.asarray(datasets)
        if components.shape != datasets.shape:
            raise ValueError("components and datasets must align")
        self.size = components.size
        self.groups = []                                  # per dataset: list of index arrays
        for ds in sorted(set(datasets)):                  # fixed order -> deterministic sampling
            idx = np.flatnonzero(datasets == ds)
            comp = components[idx]
            order = np.argsort(comp, kind="stable")
            comp_sorted, idx_sorted = comp[order], idx[order]
            cuts = np.flatnonzero(comp_sorted[1:] != comp_sorted[:-1]) + 1
            self.groups.append(np.split(idx_sorted, cuts))

    def sample(self, rng) -> np.ndarray:
        parts = []
        for groups in self.groups:
            pick = rng.integers(0, len(groups), len(groups))
            parts.extend(groups[i] for i in pick)
        return np.concatenate(parts)


def _percentile_ci(values, level=CI_LEVEL):
    lo, hi = np.percentile(values, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)


def paired_bootstrap_delta_eer(y, s_new, s_ref, components, datasets, B=DEFAULT_BOOTSTRAP_B, seed=0) -> dict:
    """Delta EER = EER(new) - EER(reference) on the SAME clips, 95% percentile CI.

    Both models are scored on identical resampled clips (paired). Resamples in which either
    EER is undefined (a class missing, constant scores) are discarded and counted.
    """
    y, s_new, s_ref = np.asarray(y), np.asarray(s_new, dtype=float), np.asarray(s_ref, dtype=float)
    if not (y.shape == s_new.shape == s_ref.shape):
        raise ValueError("labels and both score vectors must cover the same clips in the same order")
    point_new, point_ref = eer_metric(y, s_new), eer_metric(y, s_ref)
    if not (point_new.defined and point_ref.defined):
        return {"delta_eer": None, "ci_low": None, "ci_high": None, "B": B, "n_valid": 0, "n_invalid": 0, "seed": seed,
                "undefined_reason": point_new.reason or point_ref.reason}
    resampler = ComponentResampler(components, datasets)
    rng = np.random.default_rng(seed)
    deltas, invalid = [], 0
    for _ in range(B):
        idx = resampler.sample(rng)
        a, b = eer_metric(y[idx], s_new[idx]), eer_metric(y[idx], s_ref[idx])
        if a.defined and b.defined:
            deltas.append(a.value - b.value)
        else:
            invalid += 1
    if len(deltas) < 2:
        return {"delta_eer": point_new.value - point_ref.value, "ci_low": None, "ci_high": None, "B": B,
                "n_valid": len(deltas), "n_invalid": invalid, "seed": seed, "undefined_reason": "too few valid resamples"}
    lo, hi = _percentile_ci(deltas)
    return {"delta_eer": point_new.value - point_ref.value, "ci_low": lo, "ci_high": hi, "B": B,
            "n_valid": len(deltas), "n_invalid": invalid, "seed": seed, "undefined_reason": None}


def bootstrap_eer_ci(y, s, components, datasets, B=DEFAULT_BOOTSTRAP_B, seed=0) -> dict:
    """Component-level percentile CI of a single EER (used where the contract asks for CIs only)."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    point = eer_metric(y, s)
    if not point.defined:
        return {"eer": None, "ci_low": None, "ci_high": None, "B": B, "n_valid": 0, "undefined_reason": point.reason}
    resampler = ComponentResampler(components, datasets)
    rng = np.random.default_rng(seed)
    values = [m.value for m in (eer_metric(y[i], s[i]) for i in (resampler.sample(rng) for _ in range(B))) if m.defined]
    if len(values) < 2:
        return {"eer": point.value, "ci_low": None, "ci_high": None, "B": B, "n_valid": len(values),
                "undefined_reason": "too few valid resamples"}
    lo, hi = _percentile_ci(values)
    return {"eer": point.value, "ci_low": lo, "ci_high": hi, "B": B, "n_valid": len(values), "undefined_reason": None}


def read_delta_ci(ci_low, ci_high, two_sided=False) -> str:
    """Contract section 9.2 reading rule."""
    if ci_low is None or ci_high is None:
        return "undefined"
    if two_sided:
        return "supports (M_new better)" if ci_high < 0 else "supports (M_new worse)" if ci_low > 0 else "inconclusive"
    return "evidence for" if ci_high < 0 else "evidence against" if ci_low > 0 else "inconclusive"
