# Current status of the Stage 1 data split (P0)

**Status: FROZEN for the Stage 1 M0 baseline.** The split is an *internal baseline split*, not the full research protocol. The Internal Test split has **not** been opened for evaluation, predictions, metrics or model selection.

Authoritative record: [`stage1_m0_split_contract_v1.json`](stage1_m0_split_contract_v1.json), status field `STAGE1_BASELINE_SPLIT_FROZEN_NOT_FULL_RESEARCH_PROTOCOL`, protocol label `P0_grouped_course`.

## 1. What was split

All **1,520 course clips** (4-second, 16 kHz, mono) from three datasets are assigned to exactly one of Train, Validation or Internal Test. Only Train fits the model. External datasets (MLAAD-tiny, PhonemeDF) are not part of this split.

## 2. Allocation (from the contract and the split documentation)

| Split | Clips | Real | Fake | ASVspoof5 (Real / Fake) | CodecFake (Real / Fake) | M-AILABS (Real / Fake) |
|---|---:|---:|---:|---|---|---|
| **Train** | 1,000 | 580 | 420 | 210 / 210 | 210 / 210 | 160 / 0 |
| **Validation** | 260 | 170 | 90 | 45 / 45 | 45 / 45 | 80 / 0 |
| **Internal Test** | 260 | 170 | 90 | 45 / 45 | 45 / 45 | 80 / 0 |
| **Total** | 1,520 | 920 | 600 | 300 / 300 | 300 / 300 | 320 / 0 |

- Per-split totals and Real/Fake counts are in the contract (`counts`); the per-dataset Real/Fake breakdown is in the split documentation PDFs.
- M-AILABS contains **Real recordings only**. Its four speaker-level components of 80 clips each were assigned 2 to Train, 1 to Validation and 1 to Test, so class proportions differ slightly between splits (Train 58.0% Real; Validation and Test 65.4% Real).
- Role of each split under the contract: Train fits the preprocessing and the classifier; Validation is used for model/threshold choices; Internal Test is held back (see section 5).

## 3. How the groups were kept together

Clips were first grouped *within each dataset* by documented source group and by known speaker ID (connected components), and entire groups were assigned to one split. This prevents a documented source family or known speaker from appearing in more than one split of the same dataset. The assignment is deterministic (seed `voice-document-b-protocol-plan-v1-20261116`, master-manifest hash pinned).

## 4. The split contract and its SHA-256 hashes

[`stage1_m0_split_contract_v1.json`](stage1_m0_split_contract_v1.json) is a small, public, per-clip-free record of the frozen split. Fields: `schema`, `status`, `research_protocol`, `purpose`, `master_sha256`, `candidate_json_sha256`, `split_seed`, `counts` (per split: totals, Real/Fake, per dataset), `split_files_sha256`, `fit_policy`, `selection_policy`, `test_policy`, `metrics`, `known_limitations`, `note`.

The actual split files (`train.csv`, `validation.csv`, `test.csv`) list individual recordings and are **not** in this public repository. The contract pins them by **SHA-256**, a fingerprint of the exact bytes of a file: if even one row changes, the hash changes.

| Pinned object | SHA-256 (from the contract) |
|---|---|
| Master manifest (`master_manifest_v1.csv`) | `314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb` |
| `train.csv` | `e7d09933d0910c3c9c34b1e0195a4bf3e0b7f1544ea2a38410e2fb794d9d777e` |
| `validation.csv` | `1e8a43ef3fdb7cf0e1cbdb2e6afdc70313a18343ca6c90d863cf7de9cdfcbb3e` |
| `test.csv` | `9f703f4b512e1d4198347bb9431aafeaf95c4265e4b19422569be9e6dc7ee9bb` |

Anyone holding the private data folder can verify that they have the identical split by running [`stage3-results/src/check_data.py`](../../stage3-results/src/check_data.py), which compares the manifest and the Train/Validation files with these hashes and checks the audio files. (It deliberately does not open the Test file.) The same hashes are recorded in [`../results/m0/validation_metrics.json`](../results/m0/validation_metrics.json) for the files that M0 actually read.

## 5. Policies in the contract

- **Fit:** fit preprocessing and Logistic Regression on Train only.
- **Selection:** choose hyperparameters and any decision threshold using Validation only.
- **Test:** do not inspect test scores or labels for model selection; the contract reserves **one final sealed M0 test evaluation**. That evaluation **has not been performed**: no M0 result in this repository uses the Internal Test split.

## 6. Why the two PDFs still say "Candidate"

[`Stage1_Baseline_Split_Rationale_and_Audit_EN.pdf`](Stage1_Baseline_Split_Rationale_and_Audit_EN.pdf) (6 pages) and [`Stage1_Baseline_Split_One_Page_Brief_EN.pdf`](Stage1_Baseline_Split_One_Page_Brief_EN.pdf) (1 page) were written on 16 November 2026, **before** P0 was frozen and before M0 was trained. At that time the split was a structurally audited candidate (their status line: "NOT yet a locked evaluation protocol"). They are kept **unchanged** as historical records of the rationale and the audit evidence. The allocation numbers in them are the same as in the frozen contract; only their status wording is out of date. Where they disagree about status, this file and the contract prevail.

## 7. Limitations of P0 and its difference from the overall research protocol

What P0 is: a grouped, in-domain baseline split for Stage 1, enough to measure M0 reproducibly.

What P0 is **not**:
- **Not an unseen-system test.** All 11 spoofing systems (A09-A16, dac, funcodec, speech_tokenizer) appear in both Train and Validation (checked on the Train and Validation split files), so P0 cannot measure generalisation to unseen generators. Leave-one-system-out (P1) and cross-dataset (P2) experiments are different research questions and belong to the full research protocol governed by Document B (see [`../../stage2-design/`](../../stage2-design/)).
- **Not proof of leakage-free independence.** Grouping uses *recorded* source and speaker identifiers within each dataset. For ASVspoof5 the source group is a per-clip identifier, not a proven parent recording; cross-dataset speaker/source overlap and acoustic near-duplicates were not ruled out (contract `known_limitations`; [provenance diagnostic](../eda/tables/course_provenance_diagnostic_v1.json)).
- **Dataset-label confounding.** M-AILABS is Real-only, so a model could learn "audiobook-like = Real".
- **Small subgroups.** In Validation and Test only one 80-clip M-AILABS speaker group exists per split.
- **Timing.** The full downstream evaluation contract (metrics, thresholds, comparison protocol for later models) was not completely locked before M0 Validation results were viewed; later experiments need a prospectively fixed protocol.

## 8. Where to go next

- M0 results: [`../results/m0/README.md`](../results/m0/README.md)
- Official baseline notebook: [`../notebooks/stage1_m0_academic_baseline.ipynb`](../notebooks/stage1_m0_academic_baseline.ipynb)
- Stage 1 landing page: [`../README.md`](../README.md)
