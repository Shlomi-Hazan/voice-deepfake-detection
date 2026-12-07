# Stage 1 - Review (Advanced Topics in Machine Learning, HIT)

Landing page for everything produced in Stage 1 of the *Voice Deepfake Detection* project: the literature review, the data review (EDA), the first baseline (M0) and the documentation that connects them.

## 1. The project in brief

**Goal.** Build a detector for synthetic speech and study **generalisation**: does a detector that works on the spoofing methods it was trained on still work when the method (or dataset) was never seen? The gap between performance on known and on new conditions is the central theme of the course project.

**Metric.** Equal Error Rate (**EER**): the error rate at the point where false alarms (Real flagged Fake) equal misses (Fake accepted as Real). Random guessing gives about 50%; lower is better. ROC-AUC is reported as a secondary metric.

**Authors.** Shlomi Hazan and Maayan Adler.

## 2. What Stage 1 required, and what we delivered

Stage 1 (15% of the course grade) asks for a literature review, a data review, and a first baseline with an EER. The approved submission consists of **three separate files**:

| # | Deliverable | Format (approved by the instructor) | Official file |
|---|---|---|---|
| 1 | **Literature Review** | 4 pages; page 4 contains References only | [`report/Voice_Deepfake_Literature_Review_Stage1_Final_EN.pdf`](report/Voice_Deepfake_Literature_Review_Stage1_Final_EN.pdf) |
| 2 | **EDA Summary** | 2 pages | [`eda/Voice_Deepfake_EDA_Stage1_Summary_EN.pdf`](eda/Voice_Deepfake_EDA_Stage1_Summary_EN.pdf) (revised 28 Nov 2026) |
| 3 | **Academic Baseline Notebook** | Jupyter notebook with code, explanations and results | [`notebooks/stage1_m0_academic_baseline.ipynb`](notebooks/stage1_m0_academic_baseline.ipynb) |

Everything else in this folder is supporting or historical material (see section 8).

## 3. Overview of the pipeline

```mermaid
flowchart LR
    A["Source datasets<br/>ASVspoof 5, CodecFake, M-AILABS<br/>(+ MLAAD-tiny, PhonemeDF)"] --> B["4-second 16 kHz crops<br/>+ master manifest<br/>(3,310 clips)"]
    B --> C["EDA<br/>tables and reports"]
    B --> D["Frozen P0 split<br/>Train 1,000 / Validation 260<br/>Internal Test 260 (sealed)"]
    D --> E["M0: 20 MFCC mean+std<br/>StandardScaler + Logistic Regression"]
    E --> F["Validation results<br/>EER 30.00%, ROC-AUC 0.7982"]
```

The Internal Test split is never read by M0 or by any tool in this repository.

## 4. Data behind the experiment

The audio is **not** in this repository (course data and third-party datasets; it is shared privately between the authors).

| Dataset | Real | Fake | What it contains |
|---|---:|---:|---|
| ASVspoof 5 | 300 | 300 | Speech from the ASVspoof 5 development subset (text-to-speech and voice-conversion attacks A09-A16) |
| CodecFake | 300 | 300 | Neural-codec resynthesis (3 codecs); Real/Fake come in pairs from the same source recording |
| M-AILABS | 320 | 0 | **Real audiobook recordings only** (English, US and UK) |

These 1,520 clips are the *course core* used for the baseline. The EDA also characterised two external datasets that are not part of the baseline: MLAAD-tiny (395 Real / 395 Fake) and PhonemeDF (200 / 800), for a total of 3,310 clips (1,515 Real / 1,795 Fake) in the master manifest.

**How the audio clips were created.** All clips are uniform **4-second, 16 kHz, mono, 16-bit PCM** crops of longer source recordings, cut at the centre. ASVspoof 5, M-AILABS, MLAAD-tiny and PhonemeDF clips are cropped independently; CodecFake Real/Fake pairs are cropped together so both share the same segment ([`eda/tables/crop_policies_v1.csv`](eda/tables/crop_policies_v1.csv)). Each clip is listed in a **master manifest** whose SHA-256 is pinned (`314079ba...c589cb`), so any later change to the data is detectable.

**Important data properties** (documented in the EDA): M-AILABS is Real-only, so a pooled classifier can learn dataset origin instead of synthesis; recording-level properties such as loudness and silence differ between classes in some datasets; speaker/source overlap across datasets was not fully ruled out.

## 5. How the data was split

The 1,520 course clips are divided once, by group (documented source group and known speaker, within each dataset), into the frozen **P0 split**:

| Split | Clips | Real | Fake |
|---|---:|---:|---:|
| Train | 1,000 | 580 | 420 |
| Validation | 260 | 170 | 90 |
| Internal Test | 260 | 170 | 90 |

Train fits the model; Validation is used for evaluation of M0; the Internal Test split has **not** been opened. P0 is an internal *baseline* split, not the full research protocol (it does not test unseen spoofing systems). Full details, hashes and limitations: [`split-protocol/CURRENT_SPLIT_STATUS.md`](split-protocol/CURRENT_SPLIT_STATUS.md).

## 6. The M0 baseline model

M0 is intentionally simple: for each clip, the mean and standard deviation over time of 20 MFCC coefficients (40 features), standardised with a `StandardScaler` fitted on Train, then a Logistic Regression (`C` = 1.0, `random_state` = 42). The score is the probability of "Fake" (higher = more Fake). It sets a transparent reference for stronger models in later stages; no hyperparameter was tuned.

## 7. Results (Validation only)

| Subset | n (Real / Fake) | EER | ROC-AUC |
|---|---|---:|---:|
| All Validation | 260 (170 / 90) | **30.00%** | **0.7982** |
| ASVspoof5 | 90 (45 / 45) | 24.44% | 0.8336 |
| CodecFake | 90 (45 / 45) | 44.44% | 0.6188 |
| ASVspoof5 + CodecFake | 180 (90 / 90) | 34.44% | 0.7411 |
| M-AILABS (Real only) | 80 (80 / 0) | not defined | not defined |

How to read these, the structure of the results file and the M-AILABS numbers: [`results/m0/README.md`](results/m0/README.md). The CodecFake EER of ~41.11% in an early draft notebook is superseded by 44.44% (one shared, interpolated EER implementation).

**Limitations of the experiment.**
- One baseline model on one internal split; no uncertainty analysis. Subsets have only 45 Real and 45 Fake clips and are not independent samples.
- No unseen-generator or cross-dataset test was run, so the numbers say nothing about generalisation to new attacks.
- Possible shortcuts (dataset origin, loudness, silence, channel) were identified by the EDA but not tested causally in M0.
- Provenance is incomplete (for example ASVspoof 5 source-group IDs are per clip, not proven parent recordings).
- The full evaluation contract for later experiments was not completely fixed before M0 Validation results were viewed.

## 8. Folder guide

| Folder | Contents | Start with |
|---|---|---|
| [`report/`](report/) | Official literature review; `drafts/` (historical drafts); `internal-review/` (extended Document A, EN + HE) | [`report/README.md`](report/README.md) |
| [`eda/`](eda/) | EDA Summary (official, 2 pp) and Full EDA report (13 pp, supporting), both PDF, updated 28 Nov 2026 | [`eda/README.md`](eda/README.md) |
| [`eda/tables/`](eda/tables/) | The 16 aggregate EDA result tables | [`eda/tables/README.md`](eda/tables/README.md) |
| [`eda/supporting/`](eda/supporting/) | Historical EDA analyses (synthesis, listening/spectrogram review) and two audit outputs; filtered for publication | [`eda/supporting/README.md`](eda/supporting/README.md) |
| [`notebooks/`](notebooks/) | Official baseline notebook; `historical/` earlier notebooks (superseded) | [`notebooks/historical/README.md`](notebooks/historical/README.md) |
| [`split-protocol/`](split-protocol/) | Frozen split contract and split documentation | [`split-protocol/CURRENT_SPLIT_STATUS.md`](split-protocol/CURRENT_SPLIT_STATUS.md) |
| [`error-analysis/`](error-analysis/) | Where M0 fails and why (exploratory; Train + Validation only) | [`error-analysis/README.md`](error-analysis/README.md) |
| [`results/m0/`](results/m0/) | Reference Validation metrics (`validation_metrics.json`) | [`results/m0/README.md`](results/m0/README.md) |

Related code outside this folder: shared EER, configuration and checks in [`../stage3-results/src/`](../stage3-results/src/); unit tests in [`../stage3-results/tests/`](../stage3-results/tests/); data-preparation and audit scripts (provenance only) in [`../tools/data-prep/`](../tools/data-prep/), which also holds the read-only **Stage 2 protocol-planning** scripts ([`validation/README.md`](../tools/data-prep/validation/README.md)) and the historical dataset-preparation scripts ([`dataset-prep/README.md`](../tools/data-prep/dataset-prep/README.md)). Stage 2 design documents: [`../stage2-design/`](../stage2-design/).

**Not official submission files:** the Full EDA report, `report/drafts/`, `report/internal-review/`, `notebooks/historical/`, the split PDFs and everything under `results/`, `eda/tables/` and `eda/supporting/`.

**Dated material:** documents written before 16 Nov 2026 (`eda/supporting/`, the two split PDFs) describe the split as a *candidate* and M0 as pending. The current state is in `split-protocol/CURRENT_SPLIT_STATUS.md` and `results/m0/README.md`.

## 9. Reproducing the baseline

Short version (full instructions in [`../REPRODUCING.md`](../REPRODUCING.md)):

```bash
conda env create -f environment.yml && conda activate voice-deepfake
export DATA_DIR=/absolute/path/to/Recordings        # private data folder
python stage3-results/src/check_data.py             # integrity check
python -m unittest discover -s stage3-results/tests # EER unit tests
# run stage1-review/notebooks/stage1_m0_academic_baseline.ipynb, then:
python stage3-results/src/verify_m0.py              # expect: RESULT: M0 REPRODUCED
```

**What is and is not reproducible.** M0 can be re-run and verified *given the private data folder*. The preparation of the data (cropping, manifest, split construction) cannot be re-run from scratch because the original dataset archives were deleted after sampling; the artefacts are provided as a frozen, hash-pinned package, and the scripts in `tools/data-prep/` document how they were produced (reference only; see their READMEs for what can and cannot be re-run).
