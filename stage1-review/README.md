# Stage 1 - Review (week 4, 15%)

## Stage 1 submission files (three separate deliverables)
| # | Deliverable | Format (approved by the instructor) | Official file |
|---|---|---|---|
| 1 | **Literature Review** | 4 pages; page 4 contains References only | [`report/Voice_Deepfake_Literature_Review_Stage1_Final_EN.pdf`](report/Voice_Deepfake_Literature_Review_Stage1_Final_EN.pdf) |
| 2 | **EDA Summary** | 2 pages | [`eda/Voice_Deepfake_EDA_Stage1_Summary_EN.pdf`](eda/Voice_Deepfake_EDA_Stage1_Summary_EN.pdf) (DOCX alongside) |
| 3 | **Academic Baseline Notebook** | Separate Jupyter notebook with code, explanations and verified M0 results | [`notebooks/stage1_m0_academic_baseline.ipynb`](notebooks/stage1_m0_academic_baseline.ipynb) |

The three deliverables are separate files.

Everything else in this folder is supporting material or historical and is **not** a submission file: `eda/Voice_Deepfake_EDA_Full_EN.*` (8-page companion report), `notebooks/historical/`, `split-protocol/`, `results/`, and every other file in `report/` (Draft 1, Draft 2 and the internal integrated review).


## Current status (28 Nov 2026)
- **Official Stage 1 baseline notebook: [`notebooks/stage1_m0_academic_baseline.ipynb`](notebooks/stage1_m0_academic_baseline.ipynb)** - executed top to bottom with real outputs. Everything under `notebooks/historical/` is superseded.
- M0 (20 MFCC mean+std, StandardScaler, Logistic Regression) has been **trained and evaluated on Validation**; the metrics below were re-checked by an independent re-run from this repository (identical to the earlier run).
- The P0 split is **frozen for M0** (contract in `split-protocol/`). It is an internal baseline split, not the full research protocol, and makes no unseen-generator claim.
- The **Internal Test split has not been opened** for evaluation, predictions or model selection.

## Contents
| Path | What it is |
|---|---|
| `report/` | **Official Literature Review PDF**, plus historical drafts and the long internal integrated review (Document A); see `report/README.md` |
| `eda/` | Data review: EDA summary (2 pp) and full EDA report (8 pp), EN, PDF + DOCX (written before M0, see its README). `eda/tables/` holds the aggregate result tables behind the numbers (no per-clip data) |
| `notebooks/stage1_m0_academic_baseline.ipynb` | **OFFICIAL Stage 1 baseline notebook** (M0), executed, Train + Validation only |
| `notebooks/historical/` | Earlier notebooks kept for traceability only (see its README); not for submission |
| `split-protocol/` | Frozen P0 split contract (counts and SHA-256 only) and the EN split documentation (see its README) |
| `results/m0/validation_metrics.json` | Reference M0 validation metrics (aggregate only) |

## M0 reference result (Validation only; Internal Test untouched)
| Subset | n (Real/Fake) | EER | ROC-AUC |
|---|---|---|---|
| All Validation | 260 (170/90) | 30.00% | 0.7982 |
| ASVspoof5 | 90 (45/45) | 24.44% | 0.8336 |
| CodecFake | 90 (45/45) | 44.44% | 0.6188 |
| ASVspoof5 + CodecFake | 180 (90/90) | 34.44% | 0.7411 |
| M-AILABS (Real only) | 80 (80/0) | undefined | undefined (mean fake score 0.2131; 8.75% false alarms at 0.5) |

All EERs use one shared, linearly interpolated implementation (`stage3-results/src/eer.py`).
An early draft notebook reported ~41.11% for CodecFake using an approximate per-dataset EER; that figure is superseded.

## Reproduce M0
See [REPRODUCING.md](../REPRODUCING.md) (it also lists what can and cannot be reproduced from this repository).
