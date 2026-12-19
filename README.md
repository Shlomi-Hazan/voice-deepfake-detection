# Voice Deepfake Detection

## Authors
- Shlomi Hazan ([github.com/Shlomi-Hazan](https://github.com/Shlomi-Hazan))
- Maayan Adler ([github.com/MayanMAdler](https://github.com/MayanMAdler))

Advanced Topics in Machine Learning - course project (HIT).
Can a system detect synthetic speech even when the spoofing method was never seen in training?

## Structure
| Folder | Contents |
|---|---|
| `literature/` | Research cards and academic summaries per paper (HE + EN, md + pdf) |
| `stage1-review/` | Stage 1: literature review, EDA, official M0 baseline notebook, split contract, reference results |
| `stage2-design/` | Stage 2: experiment design |
| `stage3-results/` | Shared code (`src/`: EER, config, data checks, development pool and protocol splits), unit tests, configs; Stage 3 report and competition file |
| `prompts/` | Log of AI prompts (required for submission) |
| `tools/` | Helper scripts (PDF build, figures) and `data-prep/`: EDA, manifest and split-audit scripts, read-only Stage 2 protocol-planning scripts, and historical dataset-preparation scripts (provenance; [`tools/data-prep/README.md`](tools/data-prep/README.md)) |
| `data/` | Local only, git-ignored course data |
| `docs/` | Course brief |

## Data
Audio and per-clip split files are not included in this public repository; they are shared privately between the authors. See `data/README.md`.

## Current status
Stage 1: the **official baseline notebook** is [`stage1-review/notebooks/stage1_m0_academic_baseline.ipynb`](stage1-review/notebooks/stage1_m0_academic_baseline.ipynb). M0 (MFCC + Logistic Regression) is trained and evaluated on the frozen P0 Validation split: EER 30.00%, ROC-AUC 0.7982 (ASVspoof5 24.44%, CodecFake 44.44%). The Internal Test split has not been opened. Stage 1 submission = three separate files:
1. **Literature Review** (4 pages, page 4 = References only; approved by the instructor): [`stage1-review/report/Voice_Deepfake_Literature_Review_Stage1_Final_EN.pdf`](stage1-review/report/Voice_Deepfake_Literature_Review_Stage1_Final_EN.pdf)
2. **EDA Summary** (2 pages; approved by the instructor): [`stage1-review/eda/Voice_Deepfake_EDA_Stage1_Summary_EN.pdf`](stage1-review/eda/Voice_Deepfake_EDA_Stage1_Summary_EN.pdf)
3. **Academic Baseline Notebook** (official, verified M0 results): [`stage1-review/notebooks/stage1_m0_academic_baseline.ipynb`](stage1-review/notebooks/stage1_m0_academic_baseline.ipynb)

Everything else under `stage1-review/` is supporting or historical material. Details: [`stage1-review/README.md`](stage1-review/README.md).

## Reproduce the Stage 1 baseline (M0)
```bash
conda env create -f environment.yml && conda activate voice-deepfake
export DATA_DIR=/absolute/path/to/Recordings      # private data folder
python stage3-results/src/check_data.py           # integrity check
python -m unittest discover -s stage3-results/tests
```
Then run `stage1-review/notebooks/stage1_m0_academic_baseline.ipynb` and `python stage3-results/src/verify_m0.py`. Full instructions: [REPRODUCING.md](REPRODUCING.md).
