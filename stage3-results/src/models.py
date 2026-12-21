"""Model interface and the model specifications the engine can run.

Convention: ``score`` returns a spoof score, HIGHER = MORE LIKELY FAKE (label 1).

* Binary classifiers are fitted on labelled training rows (``fit(X, y)``).
* One-class models (OC-Pure) are fitted on Real rows only. The engine passes only Real rows
  and the model refuses any Fake label, so Fake information cannot reach the scaler, the SVM
  or the threshold (contract section 8, Document B section 8.5).

Preprocessing (``StandardScaler``) lives INSIDE each model, so it is refit on exactly the rows
given to ``fit`` and nothing else: the training part of the fold (Real rows only for one-class).

Registered: M0 (MFCC), M1 (CQCC) and M2 (frozen wav2vec 2.0), all with the same LR budget.
``OCPureSVM`` exists so the engine and its tests cover the one-class code path; M3 (OC-Pure on
the M2 features) is not instantiated here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

LR_C_GRID = (0.01, 0.1, 1.0, 10.0)               # contract section 8, same grid for M0, M1, M2, M4
LR_MAX_ITER = 2000                              # as in the frozen M0
LR_SEED = 42


class BinaryLR:
    """StandardScaler + LogisticRegression; score = decision_function (log-odds of Fake)."""
    kind = "binary"

    def __init__(self, C=1.0, seed=LR_SEED, max_iter=LR_MAX_ITER):
        self.C, self.seed, self.max_iter = C, seed, max_iter
        self.pipe = None

    def fit(self, X, y):
        y = np.asarray(y)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError("binary model needs both classes in the training rows")
        self.pipe = make_pipeline(StandardScaler(),
                                  LogisticRegression(C=self.C, max_iter=self.max_iter, random_state=self.seed))
        self.pipe.fit(X, y)
        assert self.pipe.named_steps["logisticregression"].classes_.tolist() == [0, 1]
        return self

    def score(self, X):
        return self.pipe.decision_function(X)

    def score_proba(self, X):
        """Probability of Fake (used only by the historical M0 reproduction)."""
        return self.pipe.predict_proba(X)[:, 1]


class OCPureSVM:
    """OC-Pure: scaler and One-Class SVM (RBF) fitted on Real rows only; spoof_score = -decision_function."""
    kind = "oneclass"

    def __init__(self, nu=0.05, gamma="scale"):
        self.nu, self.gamma = nu, gamma
        self.scaler = self.svm = None

    def fit(self, X, y=None):
        if y is not None and np.any(np.asarray(y) != 0):
            raise ValueError("OC-Pure may only be fitted on Real rows (label 0)")
        self.scaler = StandardScaler().fit(X)                       # Real-only statistics
        self.svm = OneClassSVM(kernel="rbf", nu=self.nu, gamma=self.gamma).fit(self.scaler.transform(X))
        return self

    def score(self, X):
        return -self.svm.decision_function(self.scaler.transform(X))


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    kind: str                                     # "binary" | "oneclass"
    grid: tuple                                   # tuple of hyperparameter dicts (one entry when fixed)
    factory: Callable                             # factory(**params) -> model
    selection: str                                # "inner_cv_eer" | "fixed"
    threshold_rule: str                           # "inner_cv_eer_point" | "real_p95_inner_cv"
    features: str                                 # extractor name this spec is meant for

    def describe(self) -> dict:
        return {"model_id": self.model_id, "kind": self.kind, "grid": list(self.grid), "selection": self.selection,
                "threshold_rule": self.threshold_rule, "features": self.features}


M0_STAGE3 = ModelSpec("M0", "binary", tuple({"C": c} for c in LR_C_GRID), lambda **p: BinaryLR(**p),
                      "inner_cv_eer", "inner_cv_eer_point", "mfcc_mean_std")

# Engine-support spec for the one-class code path (tests only; M3 is not run in S3.01).
OC_PURE_ENGINE_SUPPORT = ModelSpec("OC-Pure(engine)", "oneclass", ({"nu": 0.05, "gamma": "scale"},),
                                   lambda **p: OCPureSVM(**p), "fixed", "real_p95_inner_cv", "any")

M1_STAGE3 = ModelSpec("M1", "binary", tuple({"C": c} for c in LR_C_GRID), lambda **p: BinaryLR(**p),
                      "inner_cv_eer", "inner_cv_eer_point", "cqcc_mean_std")   # same grid and inner-CV budget as M0

M2_STAGE3 = ModelSpec("M2", "binary", tuple({"C": c} for c in LR_C_GRID), lambda **p: BinaryLR(**p),
                      "inner_cv_eer", "inner_cv_eer_point", "wav2vec2_base_l1-12avg_mean_std")  # same budget as M0/M1

REGISTRY = {"M0": M0_STAGE3, "M1": M1_STAGE3, "M2": M2_STAGE3}       # M3 and M4 are intentionally absent
