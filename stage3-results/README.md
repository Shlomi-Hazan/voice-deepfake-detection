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
| `tests/test_splits.py` | Unit tests (synthetic fixtures; tests that need the private data skip without `DATA_DIR`) |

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
