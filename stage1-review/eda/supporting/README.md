# EDA supporting documents

Written analysis and audit outputs from the Stage 1 EDA that are **not** submission files and **not** result tables. They preserve reasoning and evidence that the two EDA reports only summarise. All were produced on 2026-11-15/16, i.e. **before** the P0 split was frozen and before M0 was run, so some "next steps" in them are outdated (each file carries a notice saying so).

| File | What it is | Version in this repository | Status |
|---|---|---|---|
| [`voice_eda_stage1_synthesis_v1.md`](voice_eda_stage1_synthesis_v1.md) | Integrated EDA and split-feasibility synthesis for all five datasets: scope, metadata, acoustic medians, shortcut risks (descriptive AUCs), split-feasibility conclusions, the `NO PROTOCOL LOCK` decision at that time and the P2 cross-dataset directions | Verbatim body, notice added | Historical (section 7 "Remaining gates" is superseded) |
| [`voice_eda_spectrogram_analysis_v1.md`](voice_eda_spectrogram_analysis_v1.md) | Qualitative listening and spectrogram analysis of 12 heuristically selected clips; confound list | Verbatim body, notice added | Historical, exploratory |
| [`voice_eda_listening_review_v1.filtered.md`](voice_eda_listening_review_v1.filtered.md) | Listening procedure and the listener's category-level observations | **Filtered**: the 12 clip/source identifiers replaced by `[ID omitted]`; the rest verbatim | Historical, exploratory |
| [`master_summary_v1.json`](master_summary_v1.json) | Validation summary of the master manifest (counts per dataset and label, per-dataset manifest hashes, warnings) | Byte-identical copy | Final (aggregate) |
| [`cross_dataset_audit_v1.filtered.txt`](cross_dataset_audit_v1.filtered.txt) | Output of the read-only cross-dataset leakage audit (no shared hashes or IDs between datasets; absence is not proof of independence) | **Filtered**: two absolute local paths replaced by `<DATA_DIR>` | Final (Stage 1 evidence) |

Notes

- The listening observations are one listener's non-blind impressions of 12 clips; they are illustrative, not statistical evidence.
- Not copied: the five spectrogram PNGs and `selection_v1.csv` of the listening sample (their titles and rows contain clip identifiers, and they depict course audio); `listening_notes_v1.md` (an empty worksheet with the same identifiers); per-clip acoustic tables; and `protocol_split_candidates_v1.json` (per-role clip lists). They remain in the private data folder. The figures can be regenerated without identifiers by `tools/data-prep/eda/eda_voice_listen_spectrogram_v1.py` if they are needed for the Stage 3 report or presentation.
- Current state of the split and the baseline: [`../../split-protocol/CURRENT_SPLIT_STATUS.md`](../../split-protocol/CURRENT_SPLIT_STATUS.md), [`../../results/m0/README.md`](../../results/m0/README.md).
- Aggregate result tables: [`../tables/README.md`](../tables/README.md). Back to [`../README.md`](../README.md).
