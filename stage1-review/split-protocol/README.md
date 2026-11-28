# Split protocol: documentation of the frozen P0 split

This folder documents how the 1,520 course clips were divided into Train, Validation and Internal Test for the Stage 1 baseline (M0). **Start with [`CURRENT_SPLIT_STATUS.md`](CURRENT_SPLIT_STATUS.md)**: it states the up-to-date status.

## Files

| File | What it is | Status |
|---|---|---|
| [`CURRENT_SPLIT_STATUS.md`](CURRENT_SPLIT_STATUS.md) | Current split status, allocation table, hashes, policies, limitations | **Current - read first** |
| [`stage1_m0_split_contract_v1.json`](stage1_m0_split_contract_v1.json) | Machine-readable contract of the frozen split: counts, seed, SHA-256 of the manifest and split files, fit/selection/test policies, known limitations. Contains no per-clip data | **Authoritative** |
| [`Stage1_Baseline_Split_Rationale_and_Audit_EN.pdf`](Stage1_Baseline_Split_Rationale_and_Audit_EN.pdf) | 6-page methodology note: why the split was designed this way and the audit evidence | Historical (pre-freeze), unchanged |
| [`Stage1_P0_Split_Audit_Summary_EN.md`](Stage1_P0_Split_Audit_Summary_EN.md) | English translation of the internal Hebrew audit note of 27 Nov 2026 (structural checks of P0, limitations, "conditional go"). Internal historical note, not a submission file; written before the freeze was documented here, see its header | Historical, translation |
| [`Stage1_Baseline_Split_One_Page_Brief_EN.pdf`](Stage1_Baseline_Split_One_Page_Brief_EN.pdf) | 1-page summary of the same | Historical (pre-freeze), unchanged |

## In short

- P0 is **frozen for the M0 baseline**: Train 1,000 / Validation 260 / Internal Test 260 clips.
- The two PDFs call the split a "candidate" because they were written (16 Nov 2026) before the freeze and before M0 was trained. They were not rewritten; the contract and `CURRENT_SPLIT_STATUS.md` supersede their status wording.
- The per-clip files `train.csv`, `validation.csv`, `test.csv` are private (not in this repository). The contract pins each by SHA-256 so that anyone with the private data can verify they hold the identical split (`stage3-results/src/check_data.py`).
- P0 is a baseline split, **not** the full research protocol: it does not test unseen spoofing systems or cross-dataset generalisation.
- The Internal Test split has not been used to evaluate M0.

## Related

- M0 results: [`../results/m0/README.md`](../results/m0/README.md)
- Official notebook: [`../notebooks/stage1_m0_academic_baseline.ipynb`](../notebooks/stage1_m0_academic_baseline.ipynb)
- Data-set level split planning tables: [`../eda/tables/`](../eda/tables/) (split-feasibility files; planning input, not the frozen split)
