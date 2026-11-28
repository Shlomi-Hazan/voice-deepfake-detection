# Frozen P0 split documentation

**Current status:** the P0 split is frozen for the Stage 1 M0 baseline (see the contract below); M0 has been trained and evaluated on Validation only. The Internal Test split has not been opened for evaluation. Current results and the official notebook: [`../README.md`](../README.md).

| File | Notes |
|---|---|
| `stage1_m0_split_contract_v1.json` | Authoritative record of the frozen Stage 1 split (counts, seed, SHA-256 of master manifest and split CSVs, policies, limitations). Contains no per-clip information. |
| `Stage1_Baseline_Split_One_Page_Brief_EN.pdf`, `Stage1_Baseline_Split_Rationale_and_Audit_EN.pdf` | **HISTORICAL** (pre-freeze, kept unchanged). Methodology notes dated 16 Nov 2026, written **before** M0 training. Their status line ("candidate, not yet a locked evaluation protocol") is superseded by the contract above (status `STAGE1_BASELINE_SPLIT_FROZEN_NOT_FULL_RESEARCH_PROTOCOL`). Allocation numbers are unchanged. |

The per-clip split files (`train.csv`, `validation.csv`, `test.csv`) are NOT in this repository (course/data policy). They are distributed through the private shared data folder; their SHA-256 values are pinned in the contract and checked by `stage3-results/src/check_data.py`.
The Internal Test split must not be opened for model selection.
