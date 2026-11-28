# Data review (EDA)

- `Voice_Deepfake_EDA_Stage1_Summary_EN.pdf/.docx` - 2-page insertable summary.
- `Voice_Deepfake_EDA_Full_EN.pdf/.docx` - full 8-page report.
- `tables/` - aggregate result tables and JSON summaries that the reports quote (verified against the reports). No per-clip rows, no file names.

**Historical-status note:** the reports are dated 15 Nov 2026 (before M0) and therefore describe M0 as pending. M0 has since been trained and evaluated on Validation; see [`../README.md`](../README.md) for the current status and results.

The only change made for publication: the 12 recording identifiers in the listening-sample table of the Full report were replaced by `[ID omitted]` (text otherwise identical; layout and page count unchanged). Scripts that produced the tables: `tools/data-prep/eda/`. Per-clip EDA tables (e.g. `acoustic_per_file`) stay in the private data folder.
