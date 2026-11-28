# Data review (EDA)

- [`Voice_Deepfake_EDA_Stage1_Summary_EN.pdf`](Voice_Deepfake_EDA_Stage1_Summary_EN.pdf) - **Stage 1 EDA Summary: the official submission document, 2 pages** (revised 28 Nov 2026).
- [`Voice_Deepfake_EDA_Full_EN.pdf`](Voice_Deepfake_EDA_Full_EN.pdf) - **Full EDA: expanded research report, 13 pages** (original EDA of 15 Nov 2026 with a source-verified methodology addendum and a post-EDA P0/M0 update, both dated 28 Nov 2026). Supporting material, not a submission file.
- Both reports are PDF only; the earlier DOCX versions were removed (they remain in the Git history).
- [`tables/`](tables/) - the 16 aggregate result tables and JSON summaries that the reports quote (verified against the reports); no per-clip rows, no file names. Guide to every file: [`tables/README.md`](tables/README.md).
- [`supporting/`](supporting/) - historical written analyses (integrated EDA synthesis, listening/spectrogram review) and two audit outputs, with notices and, where needed, identifiers removed. Guide: [`supporting/README.md`](supporting/README.md).
- **Spectrograms and listening sample:** the five spectrogram figures appear inside the Full EDA PDF. The standalone image files and the selection file of the 12 listened clips remain in the private local data folder (`Recordings/_integration/eda/listening_spectrograms_v1/`) and are not stored separately in Git. The written analysis of them is in [`supporting/`](supporting/).
- Which reports are official: only the **EDA Summary** (2 pages) is a Stage 1 submission file; the Full report is supporting material. See [`../README.md`](../README.md).

**Status (28 Nov 2026):** both reports were updated on 28 Nov 2026 and include the relevant P0 split and M0 findings (M0 Validation: EER 30.00%, ROC-AUC 0.7982; the Internal Test split has not been accessed). The EDA findings themselves are descriptive; M0 results are Validation-only and are documented in [`../results/m0/README.md`](../results/m0/README.md). The report text is published as supplied by the authors, unmodified.

Scripts that produced the tables: `tools/data-prep/eda/`. Per-clip EDA tables (e.g. `acoustic_per_file`) stay in the private data folder. In the public copy of `tables/metadata_eda_v1.json` the speaker-group identifiers were replaced by a per-dataset rank (documented in `tables/README.md`).
