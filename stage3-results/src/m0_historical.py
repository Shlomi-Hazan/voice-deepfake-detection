"""Mode 1: HISTORICAL M0 reproduction (Stage 1 configuration, frozen Train -> Validation).

Reproduces exactly what the official Stage 1 notebook did, through the shared feature extractor:
20 MFCC mean+std, StandardScaler fitted on Train, LogisticRegression(C=1.0, max_iter=2000,
random_state=42), score = predict_proba (probability of Fake). It uses Train and Validation only.

It writes ``validation_metrics.json`` in the notebook's schema to
``<OUTPUT_DIR>/m0_historical_repro/`` -- a different folder from the notebook's
``m0_validation_repro`` -- so nothing the notebook produced is overwritten, and then it can be
compared with the committed reference by ``verify_m0.py <that file>``.

This is NOT the Stage 3 evaluation (no CV, no tuning): see ``run_experiment.py m0-stage3``.
"""
from __future__ import annotations

import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_data import sha256_file  # noqa: E402
from config import get_output_dir, get_splits_dir  # noqa: E402
from dev_data import load_development_pool  # noqa: E402
from eer import equal_error_rate  # noqa: E402
from features import MFCCMeanStd, build_matrix  # noqa: E402
from models import BinaryLR  # noqa: E402


def run(out_dir=None, cache_dir=None) -> Path:
    from config import get_data_dir
    pool, _ = load_development_pool()
    out_dir = Path(out_dir) if out_dir else get_output_dir() / "m0_historical_repro"
    out_dir.mkdir(parents=True, exist_ok=True)
    extractor = MFCCMeanStd()
    X = build_matrix(pool, extractor, get_data_dir(), cache_dir or get_output_dir() / "feature_cache")
    is_val = (pool["role"] == "validation").to_numpy()
    y = pool["label_binary"].to_numpy().astype(np.int64)
    assert (~is_val).sum() == 1000 and is_val.sum() == 260
    model = BinaryLR(C=1.0, seed=42, max_iter=2000).fit(X[~is_val], y[~is_val])
    scores = model.score_proba(X[is_val])
    val, yv = pool[is_val], y[is_val]
    dataset_results = {}
    for name in ("ASVspoof5", "CodecFake", "ASVspoof5+CodecFake"):
        mask = (val["dataset"].isin(["ASVspoof5", "CodecFake"]) if name == "ASVspoof5+CodecFake"
                else val["dataset"] == name).to_numpy()
        dataset_results[name] = {"n": int(mask.sum()), "real": int((yv[mask] == 0).sum()), "fake": int((yv[mask] == 1).sum()),
                                 "eer": float(equal_error_rate(yv[mask], scores[mask])),
                                 "roc_auc": float(roc_auc_score(yv[mask], scores[mask]))}
    ma = (val["dataset"] == "M-AILABS").to_numpy()
    assert ma.sum() == 80 and np.all(yv[ma] == 0)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_scope": "frozen P0 Train (1000) and Validation (260) only; no Test files accessed",
        "configuration": {**{k: v for k, v in extractor.config().items() if k != "aggregation" and k != "feature_dtype"},
                          "aggregation": "20 MFCC means + 20 MFCC standard deviations", "feature_dtype": "float32",
                          "scaler": "StandardScaler trained on Train", "classifier": "LogisticRegression", "C": 1.0,
                          "max_iter": 2000, "random_state": 42, "class_weight": None, "positive_label": 1},
        "metrics": {"validation_all": {"n": 260, "real": int((yv == 0).sum()), "fake": int((yv == 1).sum()),
                                       "eer": float(equal_error_rate(yv, scores)), "roc_auc": float(roc_auc_score(yv, scores))},
                    "validation_by_dataset": dataset_results,
                    "validation_m_ailabs_real_only": {"n": int(ma.sum()), "mean_fake_score": float(scores[ma].mean()),
                                                      "false_alarm_rate_fixed_threshold_0_5": float(np.mean(scores[ma] >= 0.5))}},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scikit_learn": sklearn.__version__, "platform": platform.platform()},
        "inputs_sha256": {"train_csv": sha256_file(get_splits_dir() / "train.csv"),
                          "validation_csv": sha256_file(get_splits_dir() / "validation.csv"),
                          "eer_script": sha256_file(Path(__file__).resolve().parent / "eer.py")},
        "note": "Engine reproduction of the Stage 1 M0 run (mode: historical). Scores are Fake-high probabilities.",
    }
    path = out_dir / "validation_metrics.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(run())
