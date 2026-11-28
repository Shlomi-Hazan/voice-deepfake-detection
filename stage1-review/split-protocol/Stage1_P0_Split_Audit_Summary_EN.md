> **Historical internal audit note, English translation. Not one of the three Stage 1 submission files.**
>
> - **Source:** `Stage1_P0_Split_Audit_Summary_HE.md` (Hebrew, private research workspace, `Recordings/_integration/experiments/stage1_m0/docs/`), which is unchanged. This is a translation; findings, numbers, caveats and conclusions are as in the source.
> - **Audit date:** 27 November 2026 (as stated in the source heading).
> - **Omissions:** none were necessary. The source contains no recording identifiers, private paths or sensitive details. It names two files of the private consultation package and two scripts; they are mentioned by file name only, and the files are not part of this repository.
> - **Current status (not part of the translated text):** the document refers to the state at the time of the audit. Since then the P0 split files were frozen under a hash-pinned contract and the M0 baseline was evaluated on Validation; the Internal Test split has still not been opened. The *current* state is in [`CURRENT_SPLIT_STATUS.md`](CURRENT_SPLIT_STATUS.md) and [`../results/m0/README.md`](../results/m0/README.md).

---

# Fake or Real - Stage 1 / M0
## P0 split audit summary (27 November 2026)

**Decision: PASS for the structural checks; CONDITIONAL GO for using P0 as the Stage 1 baseline. The split must not be changed in response to Validation results, and the Internal Test must not be opened.**

### What was checked directly now
Sources: `Stage1_P0_All_1520_Clip_Role_Assignments_EN.csv` and `protocol_split_candidates_v1.json` from the consultation package. The checks were run on recording identifiers and planning metadata only; no WAV files and no Test scores were opened.

- 1,520 rows and unique UIDs; every UID appears in exactly one role.
- Full agreement between the CSV UID lists and the P0 lists in the JSON, for all three groups; no UID overlap between Train, Validation and Test.
- Split: Train 1,000 (580 Real, 420 Fake); Validation 260 (170 Real, 90 Fake); Internal Test 260 (170 Real, 90 Fake).
- In every role: ASVspoof5 and CodecFake are balanced between Real/Fake; M-AILABS contains Real examples only.
- All 11 spoofing systems represented in the plan (A09-A16, dac, funcodec, speech_tokenizer) appear in both Train and Validation. This is **not** an unseen-system experiment.
- The package metadata is still marked `CANDIDATES_ONLY_NOT_LOCKED`; nevertheless, according to the earlier audit report, frozen split files for M0 were produced and saved. The status of the candidates file is not the same as the status of the Stage 1 contract.

### Evidence from checks run earlier on the project computer (not reproduced now)
The consultation report documents that `audit_stage1_baseline_split_v1.py` was run on the Master Manifest: `Errors: 0`, with no documented overlap of `source_group_id` or `speaker_id` between roles **within a dataset**. `audit_codecfake_source_ancestry_v1.py` also passed: 300 Real/Fake pairs, 300 original source IDs and 600 matching crop rows. Both checks depend on the Master and on local manifests that were not included in the package, so we relied on the documented output and did not present it as a new, independent run.

### Limitations that must be written in the report
1. **ASVspoof5:** `source_group_id` represents a clip identifier and not necessarily the parent recording from which a spoof was produced. Therefore the absence of identifier overlap is not proof of complete acoustic independence.
2. **M-AILABS:** 320 Real clips only (160/80/80), from four large source/speaker groups; the model may exploit dataset differences instead of spoofing cues. The recordings are not 320 independent examples at the speaker level.
3. **Between datasets:** overlap of speakers, books or sources, and near-duplicate acoustic overlaps, were not ruled out with the metadata provided.
4. **Follow-up protocol:** P0 is an internal baseline; it does not demonstrate generalisation to new spoofing systems, and the main contract for the M1-M3 experiments still requires a separate decision before any Test is examined.

### Practical decision
- **Keep P0 and M0 unchanged.** Step 2 was completed at the level of structural checking and the documentation permitted for Stage 1.
- In the Stage 1 report we present the Validation result only: EER **30.00%** and ROC-AUC **0.7982** (from the reproduced run, `validation_metrics.json`). We note that, even after unifying the EER computation, **44.44%** was obtained on CodecFake and **24.44%** on ASVspoof5 - descriptive Validation figures only.
- The doubts regarding ASVspoof5 and the overlap between datasets will be stated explicitly; without WAV files and detailed source manifests they cannot be closed as a proven fact.
- **Do not open the Internal Test**, and do not use competition data for model selection.

**Next step:** prepare the Stage 1 report (2-3 pages) and the executed notebook, based on the literature review, the EDA, the results and the caveats above.
