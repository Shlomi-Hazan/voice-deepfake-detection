"""Equal Error Rate (EER) used by every experiment in this project.

Convention (project-wide): label 1 = fake/spoof, label 0 = real/bona fide,
and a HIGHER score means MORE LIKELY FAKE.

The function body below is copied verbatim from the original
``test_voice_eer_v1.py`` that produced the frozen M0 results (only the module
wrapper and the ``compute_eer`` alias are new), so the mathematics -- and the
M0 numbers -- are unchanged.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve


def equal_error_rate(y_true, spoof_scores):
    """Linearly interpolate the ROC crossing of FPR and FNR.

    This is a ranking metric; its crossing threshold is NOT a calibrated
    decision threshold. Hard-decision thresholds must come from validation.
    """
    labels = np.asarray(y_true)
    scores = np.asarray(spoof_scores, dtype=float)
    if labels.ndim != 1 or scores.ndim != 1 or labels.size != scores.size:
        raise ValueError("labels and scores must be equal-length 1D arrays")
    if labels.size == 0 or not np.all(np.isfinite(scores)):
        raise ValueError("nonempty input and finite scores required")
    if not np.all(np.isin(labels, [0, 1])):
        raise ValueError("labels must be binary (0=real, 1=spoof)")
    if np.unique(labels).size != 2:
        raise ValueError("EER undefined: both Real (0) and Spoof (1) required")

    fpr, tpr, _thresholds = roc_curve(labels, scores, pos_label=1, drop_intermediate=False)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    exact = np.flatnonzero(np.isclose(diff, 0.0, atol=1e-12))
    if exact.size:
        return float(fpr[exact[0]])
    ix = np.flatnonzero((diff[:-1] < 0) & (diff[1:] > 0))
    if ix.size != 1:
        raise RuntimeError("EER crossing not unique; inspect ROC")
    i = int(ix[0])
    # Linear interpolation between neighboring ROC points.
    proportion = -diff[i] / (diff[i + 1] - diff[i])
    return float(fpr[i] + proportion * (fpr[i + 1] - fpr[i]))


# Name required by CLAUDE.md section 8; identical function.
compute_eer = equal_error_rate
