# Data review (EDA)

- `Voice_Deepfake_EDA_Stage1_Summary_EN.pdf/.docx` - 2-page insertable summary.
- `Voice_Deepfake_EDA_Full_EN.pdf/.docx` - full 8-page report.
- [`tables/`](tables/) - the 16 aggregate result tables and JSON summaries that the reports quote (verified against the reports); no per-clip rows, no file names. Guide to every file: [`tables/README.md`](tables/README.md).
- [`supporting/`](supporting/) - historical written analyses (integrated EDA synthesis, listening/spectrogram review) and two audit outputs, with notices and, where needed, identifiers removed. Guide: [`supporting/README.md`](supporting/README.md).
- **Spectrograms and listening sample:** the five original spectrogram images (one per dataset) and the selection file of the 12 listened clips exist in the private local data folder (`Recordings/_integration/eda/listening_spectrograms_v1/`). They are **not in Git** because their titles and rows contain recording identifiers and they depict course audio. The written analysis of them is in [`supporting/`](supporting/).
- Which reports are official: only the **EDA Summary** (2 pages) is a Stage 1 submission file; the Full report is supporting material. See [`../README.md`](../README.md).

**Historical-status note:** the reports are dated 15 Nov 2026 (before M0) and therefore describe M0 as pending. M0 has since been trained and evaluated on Validation; see [`../README.md`](../README.md) for the current status and results.

The only change made for publication: the 12 recording identifiers in the listening-sample table of the Full report were replaced by `[ID omitted]` (text otherwise identical; layout and page count unchanged). Scripts that produced the tables: `tools/data-prep/eda/`. Per-clip EDA tables (e.g. `acoustic_per_file`) stay in the private data folder. In the public copy of `tables/metadata_eda_v1.json` the speaker-group identifiers were replaced by a per-dataset rank (documented in `tables/README.md`).
