# M0 baseline: results

Reference Validation results of the Stage 1 baseline **M0** (acoustic MFCC statistics + Logistic Regression).
The machine-readable record is [`validation_metrics.json`](validation_metrics.json) (unchanged); this page explains it. Every number below is copied from that file or from the executed official notebook.

> **The Internal Test split was not used to evaluate M0.** All results here are computed on the **Validation** split only. M0 was fitted on Train only, and the Internal Test split was never loaded, scored or inspected for any metric or model decision.

## 1. Purpose of the M0 experiment

M0 is deliberately simple. It answers one narrow question: *how well can a linear classifier separate Real from Fake recordings using only the mean and standard deviation of 20 MFCC coefficients?* It provides a controlled, reproducible reference against which stronger models (self-supervised embeddings, end-to-end networks, one-class approaches) can be compared in later stages under the same evaluation rules. It makes **no** claim about detecting synthesis-specific artefacts, robustness to unseen generators, or readiness for deployment.

## 2. Model and features

| Component | Choice (from `configuration` in the JSON) |
|---|---|
| Input | 4-second mono clips, 16 kHz (`sr_hz` 16000) |
| Front end | 20 MFCC (`n_mfcc` 20), `n_fft` 400 (25 ms), `hop_length` 160 (10 ms) |
| Aggregation | mean and standard deviation of each coefficient over time: 20 + 20 = **40 features** (stored as `float32`) |
| Scaling | `StandardScaler` fitted on Train only |
| Classifier | `LogisticRegression`, `C` = 1.0, `max_iter` = 2000, `random_state` = 42, no class weights |
| Output | probability of class 1 (Fake): **higher score = more likely Fake** |

Hyperparameters were left at their initial values and not tuned after looking at Validation.

## 3. Train and Validation data

Both splits come from the frozen P0 split (see [`../../split-protocol/CURRENT_SPLIT_STATUS.md`](../../split-protocol/CURRENT_SPLIT_STATUS.md)).

| Split | Clips | Real | Fake | ASVspoof5 | CodecFake | M-AILABS |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1,000 | 580 | 420 | 420 | 420 | 160 |
| Validation | 260 | 170 | 90 | 90 | 90 | 80 |
| Internal Test | 260 | not used for M0 | | | | |

ASVspoof5 and CodecFake Validation subsets contain 45 Real and 45 Fake clips each; M-AILABS contains Real clips only.

## 4. Results (Validation only)

| Evaluation subset | n (Real / Fake) | EER | ROC-AUC |
|---|---|---:|---:|
| **All Validation** | 260 (170 / 90) | **30.00%** | **0.7982** |
| ASVspoof5 | 90 (45 / 45) | 24.44% | 0.8336 |
| CodecFake | 90 (45 / 45) | 44.44% | 0.6188 |
| ASVspoof5 + CodecFake | 180 (90 / 90) | 34.44% | 0.7411 |
| M-AILABS (Real only) | 80 (80 / 0) | not defined | not defined |

Exact values in the JSON: overall `eer` 0.30, `roc_auc` 0.798235...; ASVspoof5 `eer` 0.24444..., `roc_auc` 0.83358...; CodecFake `eer` 0.44444..., `roc_auc` 0.61876...; ASVspoof5+CodecFake `eer` 0.34444..., `roc_auc` 0.74111.... The table rounds to two decimals (EER) and four decimals (AUC).

### What the metrics mean
- **EER (Equal Error Rate):** the error rate at the threshold where the false-alarm rate (Real flagged as Fake) equals the miss rate (Fake accepted as Real). 50% is chance level; lower is better. It is threshold-independent, so it measures ranking quality, not a deployable decision rule. EER here is the **linearly interpolated** crossing of the ROC curve, computed by one shared implementation for every subset.
- **ROC-AUC:** the probability that a randomly chosen Fake clip receives a higher score than a randomly chosen Real clip; 0.5 is chance, 1.0 is perfect.

### How to read the numbers
- Overall EER 30.00% / AUC 0.7982 shows useful but far from perfect ranking on this split.
- ASVspoof5 (24.44%) is separated markedly better than CodecFake (44.44%, close to chance level). The data do not tell *why*; possible causes (codec reconstruction, dataset differences, recording-condition shortcuts) were not tested in Stage 1.
- The pooled EER changes from 30.00% to 34.44% when the Real-only M-AILABS subset is excluded: dataset composition affects the pooled number.
- With 45 Real and 45 Fake clips per subset and dependent clips (shared sources/speakers), differences between subsets must not be over-interpreted.
- The CodecFake EER was 41.11% in an early draft notebook that used an approximate per-dataset rule; 44.44% is the reference value from the single shared EER implementation.

### M-AILABS (Real only)
M-AILABS contributes only Real recordings (80 in Validation), so EER and ROC-AUC are undefined for it. The JSON (`validation_m_ailabs_real_only`) reports two descriptive numbers: **mean Fake score 0.2131** and a **false-alarm rate of 8.75%** (7 of 80 Real clips scored at or above a fixed 0.5 threshold). The 0.5 threshold is not an independently validated operating point; the number only shows how the model treats this Real-only source. Because M-AILABS exists only as Real, it can also act as a dataset shortcut ("audiobook-like means Real"); Stage 1 did not test this.

## 5. Structure of `validation_metrics.json`

| Field | Meaning |
|---|---|
| `created_utc` | Time the metrics file was produced |
| `dataset_scope` | Confirms scope: frozen P0 Train (1,000) and Validation (260) only; no Test files accessed |
| `configuration` | The complete feature/model configuration listed in section 2 |
| `metrics.validation_all` | `n`, `real`, `fake`, `eer`, `roc_auc` on all Validation clips (EER stored as a fraction: 0.30 = 30%) |
| `metrics.validation_by_dataset` | Same fields for `ASVspoof5`, `CodecFake` and `ASVspoof5+CodecFake` |
| `metrics.validation_m_ailabs_real_only` | `n`, `mean_fake_score`, `false_alarm_rate_fixed_threshold_0_5` |
| `environment` | Python 3.11.18, numpy 2.4.6, pandas 3.1.1, librosa 0.11.0, scikit-learn 1.9.1, macOS arm64 |
| `inputs_sha256` | SHA-256 of `train.csv` and `validation.csv` (match the split contract) and of the EER script used in the original run |
| `note` | EER is interpolated from the ROC; scores are Fake-high |

`eer_script` records the hash of the original `test_voice_eer_v1.py`. In the repository the same function lives in `stage3-results/src/eer.py` (verbatim copy), so a re-run records a different file hash there; `verify_m0.py` deliberately ignores this one field.

## 6. Relationship to the official notebook

These results were produced by [`../../notebooks/stage1_m0_academic_baseline.ipynb`](../../notebooks/stage1_m0_academic_baseline.ipynb), the official Stage 1 baseline notebook (executed top to bottom; outputs match this file). Earlier notebooks in [`../../notebooks/historical/`](../../notebooks/historical/) gave the same overall numbers but are superseded.

## 7. Code and tools

| Purpose | File |
|---|---|
| EER implementation (label 1 = Fake, higher score = more Fake) | [`stage3-results/src/eer.py`](../../../stage3-results/src/eer.py) |
| EER unit tests | [`stage3-results/tests/test_eer.py`](../../../stage3-results/tests/test_eer.py) |
| Path configuration | [`stage3-results/src/config.py`](../../../stage3-results/src/config.py) |
| Data-integrity check | [`stage3-results/src/check_data.py`](../../../stage3-results/src/check_data.py) |
| Compare a re-run with this reference | [`stage3-results/src/verify_m0.py`](../../../stage3-results/src/verify_m0.py) |
| Full instructions | [`REPRODUCING.md`](../../../REPRODUCING.md) |

## 8. How to verify the results

Requires the private data folder (not in this repository).

```bash
export DATA_DIR=/absolute/path/to/Recordings
python stage3-results/src/check_data.py     # hashes of manifest, split files and 1,260 Train/Validation clips
# run the official notebook (writes to stage1-review/results/_local/, git-ignored)
python stage3-results/src/verify_m0.py      # expected last line: RESULT: M0 REPRODUCED
```

`verify_m0.py` compares every metric with this file at a tolerance of 1e-6 and checks that the model configuration and the Train/Validation CSV hashes are identical. Different library versions can produce small numeric differences. Per-clip scores and feature matrices are not committed; they stay in the local output folder.
