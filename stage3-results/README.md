# Stage 3 - Results (week 12, 30%) + competition (20%)
Deliverables: 6-8 page report, code that reproduces all results, competition submission CSV (`id,score`).
The final model must be frozen and tagged before the test clips are released.

## Shared infrastructure (S3.01, in progress)

Governing document: [`stage2-design/evaluation-contract.en.md`](../stage2-design/evaluation-contract.en.md) (v1.0).

| File | Role |
|---|---|
| `src/dev_data.py` | Development pool (P0 Train + Validation, 1,260 clips) behind a strict uid allowlist; speaker/source connected components. Opens only `train.csv` and `validation.csv`; the Internal Test file cannot be reached through it |
| `src/splits.py` | Fold assignments and train/evaluation tasks for P0-CV, P1a, P1b, P2; leakage and coverage checks; the hash guard |
| `configs/protocol_hashes.json` | SHA-256 of every fold assignment (hashes only, no uids); mirrors contract section 11 |
| `configs/environment-splits.yml` | Environment in which the assignments reproduce (split generation only) |
| `src/metrics.py` | EER/AUC with explicit undefined results, thresholds, alignment, paired component-level bootstrap |
| `src/features.py`, `src/models.py` | Feature extractors (MFCC for M0, CQCC for M1, frozen wav2vec 2.0 for M2/M3, frozen WavLM Base+ for M4) + cache (git-ignored, under `OUTPUT_DIR`); model registry (M0-M4) |
| `src/engine.py`, `src/evaluation.py` | Inner grouped CV, tuning, fold-local thresholds, scored tables, saved run records; protocol-level metrics |
| `src/m0_historical.py`, `src/run_experiment.py` | Entry point with the two M0 modes below |
| `tests/test_splits.py`, `test_metrics.py`, `test_engine.py`, `test_bootstrap.py`, `test_cqcc.py`, `test_wav2vec2.py`, `test_ocsvm.py`, `test_wavlm.py` | Unit tests (synthetic fixtures; tests that need the private data skip without `DATA_DIR`) |

### Reproducing the fold assignments

`StratifiedGroupKFold` does not give the same folds in every scikit-learn release. The pinned hashes reproduce with numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1 and scipy 1.15.3; with the versions in `environment.yml` the generator yields different folds.

`configs/environment-splits.yml` was **not** built from scratch or tested as a freshly created environment. The hashes were produced and verified in an existing Anaconda base environment that already had exactly these library versions (Python 3.13.5). Python 3.11 with these versions was not tested. Recreating the environment from the file is expected to work but is unverified; the frozen files (route B) are the verified alternative. The code therefore never trusts a version string: it compares the SHA-256 of the assignment and, on a mismatch, loads the **frozen assignment file** and verifies that file's SHA-256. If neither verifies, it stops and prints the library versions.

Either route works:

```bash
# A) regenerate in the split-generation environment and check everything
conda env create -f stage3-results/configs/environment-splits.yml && conda activate voice-deepfake-splits
export DATA_DIR=/absolute/path/to/Recordings
python stage3-results/src/splits.py verify

# B) any environment (e.g. voice-deepfake): load the frozen files, verify their SHA-256
export FROZEN_ASSIGNMENTS_DIR=/absolute/path/to/voice-deepfake-frozen-assignments/v1
python stage3-results/src/splits.py verify
```

The frozen files (`p0cv_repeat{0,1,2}_seed*.csv`, `p1a_seed20261219.csv`, `p1b_seed20261219.csv`, plus `SHA256SUMS.txt`) list one clip per line, so they are shared privately with the data package and never committed. `python stage3-results/src/splits.py generate --out DIR` writes them.

Scoring on P1a or P1b is blocked unless `configs/protocol_hashes.json` is committed and unmodified in Git.

### Running M0 (S3.01)

Two separate modes. Outputs go to the git-ignored `OUTPUT_DIR` (per-clip scores are private).

```bash
export DATA_DIR=/absolute/path/to/Recordings
export FROZEN_ASSIGNMENTS_DIR=/absolute/path/to/voice-deepfake-frozen-assignments/v1
# 1) Historical M0 (Stage 1 configuration, Train -> Validation), then verify_m0.py against the committed reference
python stage3-results/src/run_experiment.py m0-historical
# 2) Stage 3 M0 under the Evaluation Contract; --smoke is a plumbing check on a few tasks (its numbers are not results)
python stage3-results/src/run_experiment.py stage3 --model M0 --protocol all --smoke
# 3) M1 (CQCC + LR, same grid and inner-CV budget as M0); first run extracts and caches CQCC (~2.5 min)
python stage3-results/src/run_experiment.py stage3 --model M1 --protocol p0cv --smoke
# 4) M2 (frozen wav2vec 2.0 + LR, same budget): download the pinned checkpoint once (~380 MB, into the
#    Hugging Face cache outside the repo), then extract on CPU (~3 min for 1,260 clips, then cached)
python stage3-results/src/run_experiment.py fetch-checkpoint --model M2
python stage3-results/src/run_experiment.py stage3 --model M2 --protocol p0cv --smoke
# 5) M3 (OC-Pure One-Class SVM on the M2 features): reads the complete M2 cache, never extracts; it stops if
#    that cache is missing (run step 4 first on a new machine)
python stage3-results/src/run_experiment.py stage3 --model M3 --protocol all --smoke
# 6) M4 (frozen WavLM Base+ + LR, M2 pipeline with only the backbone replaced): pinned checkpoint once (~360 MiB),
#    then CPU extraction into its own cache entry
python stage3-results/src/run_experiment.py fetch-checkpoint --model M4
python stage3-results/src/run_experiment.py stage3 --model M4 --protocol all --smoke
# Tests (torch is not needed; the checkpoint checks on synthetic audio run with W2V2_INTEGRATION=1)
python -m unittest discover -s stage3-results/tests
```

Inner-CV assignments are produced in the experiment environment and are not hash-pinned; every run's `config.json` records their SHA-256, seeds and the scikit-learn version. Real (`stage3`-labelled) runs are not part of S3.01/S3.02a; smoke tables are never accepted as protocol results by the comparison code.

The M1 extractor (`features.CQCCMeanStd`) is a Python CQCC implementation adapted from Todisco et al. (2017), not an exact reproduction; its parameters and the differences from the paper are listed in its docstring and in contract section 12. Teaching notebook: `notebooks/02_m1_cqcc.ipynb` (exploration only; no reported number comes from it).

The M2 extractor (`features.Wav2Vec2LayerAvgMeanStd`) uses `facebook/wav2vec2-base` at a pinned revision (file SHA-256s checked at load), the checkpoint's own processor normalisation, the equal-weight average of Transformer layers 1-12 and mean + std (ddof 0) pooling, 1,536-d float32, on CPU with fixed threads and batch size 1. M3 reuses exactly these cached features. Parameters: its docstring and contract section 12. Attribution: `EXTERNAL_SOURCES.md`. Teaching notebook: `notebooks/03_m2_wav2vec2.ipynb`.

M3 (OC-Pure, `models.M3_STAGE3`) is `OCPureSVM` on exactly the M2 features: StandardScaler and a One-Class SVM (RBF, `nu = 0.05`, `gamma = "scale"`, other scikit-learn defaults) fitted on Real training rows only, with no tuning; spoof score = `-decision_function`. Its threshold is the 95th percentile of the pooled held-out Real scores of an inner grouped CV on the Real training clips. This targets about 5% false alarms on that inner-OOF Real training-score distribution; it does not guarantee a 5% false-alarm rate on unseen evaluation data. Details: contract section 12. Teaching notebook: `notebooks/04_m3_ocsvm.ipynb`.

M4 (`features.WavLMLayerAvgMeanStd`, `models.M4_STAGE3`) is the M2 pipeline with only the backbone replaced by frozen `microsoft/wavlm-base-plus` at a pinned revision: the same layers 1-12 average, mean + std pooling, 1,536-d float32, CPU, 4 threads, batch size 1, and the same LR budget and threshold rule. The processor settings come from the pinned checkpoint (`do_normalize=False`, so no per-clip normalisation). M4 vs M2 is a controlled comparison of two pretrained representations under the same downstream pipeline; architecture, pretraining data and objectives differ, so it does not isolate the pretraining method (contract §9.1, descriptive). Details: contract section 12; licence note: `EXTERNAL_SOURCES.md`. Teaching notebook: `notebooks/05_m4_wavlm.ipynb`.
