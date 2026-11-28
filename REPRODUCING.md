# Reproducing the Stage 1 M0 baseline

Goal: re-run M0 (20 MFCC mean+std -> StandardScaler -> Logistic Regression) on the frozen P0 split and obtain the reference Validation results (EER 30.00%, ROC-AUC 0.7982). Uses **Train and Validation only**; the Internal Test split is never opened.

## 1. Get the code
```bash
git clone https://github.com/Shlomi-Hazan/voice-deepfake-detection.git
cd voice-deepfake-detection
```

## 2. Get the data (private, not in Git)
The audio and the per-clip split CSVs are shared through the team's private data folder (access is granted by invitation; there is no public link). Download it to a local folder. The folder must have this layout (it mirrors the original `Recordings` folder, because `audio_path` values in the CSVs are relative to it):
```
<DATA_DIR>/
├── ASVspoof5/ CodecFake/ M-AILABS/ MLAAD-tiny/ PhonemeDF/   (audio)
└── _integration/
    ├── manifests/master_manifest_v1.csv
    └── experiments/stage1_m0/splits/{train,validation}.csv  (+ test.csv, which M0 never opens)
```
The data is for course use only. Do not redistribute it.

## 3. Create the environment
```bash
conda env create -f environment.yml
conda activate voice-deepfake
python -m ipykernel install --user --name voice-deepfake   # kernel used by the notebook
```
(`requirements.txt` holds the same pins for pip users; Python 3.11.)

## 4. Point the code at your data
```bash
export DATA_DIR="/absolute/path/to/Recordings"
```
or copy `stage3-results/configs/paths.example.yaml` to `paths.local.yaml` (git-ignored) and edit it. Outputs go to `stage1-review/results/_local/` (git-ignored) unless `OUTPUT_DIR` is set; the code never writes inside `DATA_DIR`.

## 5. Check the data
```bash
python stage3-results/src/check_data.py
```
Verifies the master-manifest hash, the Train/Validation CSV hashes, and that all 1,260 Train/Validation audio files exist with the expected SHA-256. Expected last line: `RESULT: ALL CHECKS PASSED`.

## 6. Unit tests (EER)
```bash
python -m unittest discover -s stage3-results/tests -v
```

## 7. Run M0
Open `stage1-review/notebooks/stage1_m0_academic_baseline.ipynb` with the `voice-deepfake` kernel and run all cells (about 10 seconds on an Apple-silicon laptop), or:
```bash
jupyter nbconvert --to notebook --execute --output-dir stage1-review/results/_local stage1-review/notebooks/stage1_m0_academic_baseline.ipynb
```

## 8. Compare with the reference
```bash
python stage3-results/src/verify_m0.py
```
Expected last line: `RESULT: M0 REPRODUCED` (tolerance 1e-6 on every metric; model configuration and split hashes must be identical). Different library versions may cause small numeric differences; the reference was produced with the versions pinned in `environment.yml`.

## What can and cannot be reproduced from this repository
| Item | Status |
|---|---|
| M0 Validation results (EER 30.00%, ROC-AUC 0.7982, per-dataset values) | **Reproducible** with the private data folder (steps above); verified identical on a re-run |
| EER implementation and its unit tests | Reproducible without any data |
| Data integrity (hashes of manifest, split CSVs, 1,260 Train/Validation clips) | Checkable with `check_data.py` (needs the data) |
| EDA tables and reports (`stage1-review/eda/`) | **Not regenerated here.** Tables are committed as results; the scripts in `tools/data-prep/` document how they were produced but need per-clip files that are not in this repository |
| Building the 4-second crops, the master manifest, the split | **Not reproducible** from this repository (step-by-step status in [`tools/data-prep/PROVENANCE_SUMMARY.md`](tools/data-prep/PROVENANCE_SUMMARY.md)): the original dataset archives were deleted after sampling; the artifacts are distributed as a frozen, hash-pinned data package |
| Internal Test evaluation | **Not part of Stage 1** and deliberately not implemented; the Test split must not be used for model selection |
| Literature review | Documents only |

## Notes
- Score convention everywhere: label 1 = fake, higher score = more fake.
- The notebook tools in `tools/data-prep/` document how the data artifacts were built; they are not part of this reproduction.
