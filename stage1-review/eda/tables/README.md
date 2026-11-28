# EDA result tables: guide to the 16 files

This folder holds the **aggregate** result tables (CSV) and summaries (JSON) produced by the Stage 1 exploratory data analysis (EDA). They are the numerical evidence behind the two EDA reports in the parent folder:

- [`../Voice_Deepfake_EDA_Stage1_Summary_EN.pdf`](../Voice_Deepfake_EDA_Stage1_Summary_EN.pdf) - official 2-page EDA Summary (submission file)
- [`../Voice_Deepfake_EDA_Full_EN.pdf`](../Voice_Deepfake_EDA_Full_EN.pdf) - 13-page expanded research report (supporting material)

Both reports were updated on 28 Nov 2026. The numbers quoted in the earlier (15 Nov 2026) versions of both reports were cross-checked against these files (dataset sizes, per-dataset RMS medians, active-energy percentages, QA flag counts, best single-feature AUC values, number of generators per dataset).

## What these tables describe

| Item | Value (from the files) |
|---|---|
| Population analysed | **3,310** four-second, 16 kHz, mono clips (master manifest SHA-256 `314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb`) |
| Course datasets (1,520 clips) | ASVspoof5 (600), CodecFake (600), M-AILABS (320, Real only) |
| Conditional external datasets (1,790 clips) | MLAAD-tiny (790), PhonemeDF (1,000) |
| Labels | 1,515 Real / 1,795 Fake |
| Nature of the data | Metadata and simple waveform statistics only. **No model was trained and no predictions were made** for any table here. |

The tables were computed **before** the M0 baseline and before the final split was frozen. They describe the whole 3,310-clip collection, so they say nothing about the Train/Validation/Test partition and contain no per-clip rows (per-clip tables stay in the private data folder). Scripts that generated them are in [`../../../tools/data-prep/`](../../../tools/data-prep/) (provenance only; they need the private data to run).

**Reading the status labels used below**

- *Final descriptive result* - a descriptive statistic cited in a report; no further analysis is needed to use it.
- *Preliminary diagnostic* - an exploratory check that points to risks; it must not be read as performance or as proof.
- *Supporting analysis* - detail behind a final result or a planning input for Stage 2.

---

## 1. Metadata

Produced by `eda_voice_metadata_v1.py` (script status in the JSON: `PASS_METADATA_EDA`, scope `metadata_only`: the waveforms were not inspected).

### [`dataset_summary_v1.csv`](dataset_summary_v1.csv)
- **Contains:** one row per dataset (5 rows): number of clips, Real (`bonafide`) and Fake (`spoof`) counts, source groups, number of known speaker IDs, rows missing a speaker ID, QA-flagged rows.
- **Purpose:** the basic composition table of the corpus.
- **Columns:** `n` clips; `spoof_pct` share of Fake; `unique_source_groups` and `group_size_distribution` (e.g. `{2: 300}` = 300 groups of two clips, a Real/Fake pair); `known_speaker_ids` / `missing_speaker_rows`; `qa_flagged_rows` / `qa_flagged_pct`; `manual_excess_silence_rows` (clips manually reported as having too much silence).
- **Shows:** ASVspoof5 and CodecFake are balanced 300/300; M-AILABS has 320 Real and **no** Fake; MLAAD-tiny is balanced (395/395); PhonemeDF is 80% Fake (200/800). MLAAD-tiny has no speaker IDs (790 rows missing).
- **Used in:** both EDA reports (composition section and key-distributions table).
- **Status:** final descriptive result.

### [`generator_distribution_v1.csv`](generator_distribution_v1.csv)
- **Contains:** 89 rows: clip counts per `dataset`, `label` and `generator_or_attack` (for Real clips the generator is `bonafide`).
- **Purpose:** list which spoofing systems exist and how many clips each contributes.
- **Shows:** ASVspoof5 has 8 spoofing systems, CodecFake 3 codecs, MLAAD-tiny 69 systems, PhonemeDF 4 systems (as stated in the Summary report). Many systems have few clips, so per-system numbers will be noisy.
- **Used in:** EDA reports (systems per dataset); input for the split-feasibility tables (section 6).
- **Status:** final descriptive result.

### [`language_distribution_v1.csv`](language_distribution_v1.csv)
- **Contains:** 12 rows: counts per `dataset`, `label` and `language`.
- **Purpose:** show whether language could act as a confounder.
- **Shows:** ASVspoof5 and CodecFake have no language recorded; M-AILABS is English (en_US 240, en_UK 80); MLAAD-tiny is mostly English (320 per class) plus German (75 per class); PhonemeDF is English only.
- **Reading note:** an empty `language` value means the language is **unknown in the metadata**; it was not inferred (see the `warnings` field of `metadata_eda_v1.json`).
- **Status:** final descriptive result.

### [`crop_policies_v1.csv`](crop_policies_v1.csv)
- **Contains:** 5 rows: how the 4-second crops were cut per dataset (`independent_center` or `paired_center`) and how many clips used each (CodecFake 600 `paired_center`; every other dataset `independent_center`).
- **Purpose:** document a processing difference that could create dataset-specific acoustic cues. In CodecFake the Real and Fake of a pair are cropped together (`paired_center`); in the others each clip is cropped independently.
- **Used in:** limitations of the acoustic and confounding analyses.
- **Status:** final descriptive result.

### [`metadata_eda_v1.json`](metadata_eda_v1.json)
- **Contains:** the full metadata EDA in one file; it is the JSON form of the tables above.
- **Fields:** `status`, `scope`, `master_manifest_sha256`, `total`, `labels`, `dataset_summary`, `generator_distribution`, `language_distribution`, `qa_flags_by_dataset_label`, `qa_flag_codes`, `crop_policies`, `top_10_speakers_per_dataset`, `warnings`.
- **Read first:** `warnings` - it lists the interpretation limits (M-AILABS is entirely Real so a pooled classifier can learn dataset origin; MLAAD-tiny speakers unknown; QA flags are not comparable across datasets; source groups must stay unsplit).
- **Note (public copy):** in `top_10_speakers_per_dataset` the speaker-group identifiers of the private research copy were replaced by a per-dataset rank (`speaker_rank`); `dataset` and `n` (clips per speaker group) are unchanged, and a `public_copy_note` field records this. No code in this repository reads that field. This is the **only** table that differs from the private copy; the identifiers remain in the Git history of earlier commits.
- **Status:** final descriptive result (machine-readable master copy, speaker identifiers removed).

## 2. Quality Assurance (QA)

Produced by `eda_voice_metadata_v1.py`. QA flags are simple, dataset-specific warnings about low-energy or silent stretches, **not** speech detection and **not** evidence of synthesis.

### [`qa_flags_by_class_v1.csv`](qa_flags_by_class_v1.csv)
- **Contains:** 9 rows: number and percentage of clips flagged per `dataset` and `label` (`n`, `flagged`, `flagged_pct`).
- **Shows:** no flags in ASVspoof5 or CodecFake; M-AILABS 15 of 320 (4.69%); MLAAD-tiny 53 of 395 per class (13.42%); PhonemeDF 35 Real and 92 Fake clips flagged.
- **Used in:** EDA reports (QA counts 0, 0, 15, 106, 127 by dataset).
- **Status:** final descriptive result.

### [`qa_flag_codes_v1.csv`](qa_flag_codes_v1.csv)
- **Contains:** 14 rows: how many clips carry each specific flag (`flag`) per dataset and label (for example `low_energy_activity`, `long_low_energy_run`).
- **Purpose:** detail behind the previous table.
- **Caution:** the flag definitions differ between datasets, so counts must not be compared across datasets as if they measured the same phenomenon.
- **Status:** supporting analysis.

## 3. Acoustic analysis

Produced by `eda_voice_acoustic_v1.py` (status `PASS_ACOUSTIC_EDA`, 3,310 files analysed). All clips are 16 kHz mono PCM16, exactly 64,000 samples; no normalisation was applied.

### [`acoustic_by_dataset_label_v1.csv`](acoustic_by_dataset_label_v1.csv)
- **Contains:** 9 rows (one per dataset and class): clip count `n` and distribution summaries of simple waveform statistics.
- **Columns:** `rms_median`/`rms_p10`/`rms_p90` (root-mean-square level), `peak_median`, `active_energy_pct_*` (share of 20 ms windows above a fixed RMS threshold of 0.01), `longest_low_energy_s_*` (longest quiet run, in seconds), `near_full_nonzero_files` (clips with samples at or near full scale, a proxy and **not** confirmed clipping), `mean_amplitude_abs_median`.
- **Purpose:** compare Real and Fake recordings on level and activity, to spot differences a classifier could exploit without detecting synthesis.
- **Shows:** e.g. ASVspoof5 Fake clips have a higher median RMS (0.117 vs 0.107) and more active windows (85.0% vs 75.5%) than Real ones, while CodecFake Real and Fake are nearly equal on these statistics. These are descriptive differences; the data do not show what causes them.
- **Used in:** EDA Summary (key distributions table) and Full report (Figure 2).
- **Status:** final descriptive result.

### [`acoustic_summary_v1.json`](acoustic_summary_v1.json)
- **Contains:** the same aggregates in JSON plus the **exact definitions** of every statistic.
- **Fields:** `status`, `master_sha256`, `audio_files_analyzed`, `definitions` (formula for RMS, peak, `near_full_pct`, `zero_sample_pct`, `active_energy_pct`, `longest_low_energy_s`, `crest_factor_db`), `dataset_label_aggregates`, `limitations`.
- **Read first:** `definitions` and `limitations` (the activity measure is an energy heuristic, not a voice-activity detector; distributions describe 4-second crops, not the full source recordings; dataset differences may be confounded with generators, speakers, language and recording conditions).
- **Status:** final descriptive result (definitions reference).

## 4. Confounding analysis

Produced by `eda_voice_confounding_v1.py` (status `PASS_CONFOUNDING_DESCRIPTIVE`, 3,310 rows, 9 features: RMS, peak, crest factor, near-full-scale share, zero-sample share, active-energy share, longest low-energy run, window-RMS mean and standard deviation).

### [`confounding_univariate_auc_v1.csv`](confounding_univariate_auc_v1.csv)
- **Contains:** 45 rows = 9 features x 5 datasets. For each dataset it asks: if one used a single simple feature alone, how well would it separate Real from Fake?
- **Columns:** `real_n`/`fake_n`, medians per class, `auc_higher_means_spoof` (AUC if larger values mean Fake), `auc_best_direction_descriptive` (the better of the two directions, chosen **after seeing the data**), `direction_of_larger_values`, `interpretation`.
- **Purpose:** an early warning for shortcut risk: if a trivial recording property already separates the classes, a model may learn it instead of synthesis artefacts.
- **Shows:** the strongest single-feature AUC per dataset: PhonemeDF 0.811 (window-RMS variability), MLAAD-tiny 0.704 (RMS), ASVspoof5 0.669 (active-energy share), CodecFake 0.540 (zero-sample share, close to chance). M-AILABS rows are `not_estimable` because that dataset has no Fake clips.
- **Important:** these AUCs are **in-sample, direction-selected descriptive values, not model performance and not a train/test estimate**; clips sharing a source group are dependent and this is not accounted for.
- **Used in:** EDA Summary ("Confounding and split feasibility") and Full report.
- **Status:** preliminary diagnostic.

### [`confounding_within_source_v1.csv`](confounding_within_source_v1.csv)
- **Contains:** 45 rows (same dataset x feature grid), a within-source check: for each source group, the difference between the mean of its Fake variants and its single Real recording.
- **Columns:** `eligible_source_groups` / `usable_source_groups`, `median_spoof_minus_real`, `fraction_sources_fake_higher`, `fraction_sources_exact_tie`, `method`.
- **Purpose:** remove between-source variation by comparing Fake and Real derived from the same source.
- **Reading note:** rows with 0 usable groups (for example ASVspoof5, which has no source-matched Real controls for its Fake clips) are empty by design, not missing.
- **Status:** preliminary diagnostic.

### [`confounding_summary_v1.json`](confounding_summary_v1.json)
- **Contains:** run metadata and limitations of the confounding analysis.
- **Fields:** `status`, `master_sha256`, `acoustic_sha256` (hash of the per-clip acoustic table it used), `rows`, `features`, `dataset_counts`, `important_limitations`.
- **Read first:** `important_limitations` (no predictions, thresholds or classifiers were fitted; AUC ignores dependence within source groups; within-source differences average Fake variants before comparing to the Real; no causal claim).
- **Status:** preliminary diagnostic (documentation of the analysis above).

## 5. Provenance

Produced by `audit_course_provenance_v1.py`, restricted to the 1,520 course clips ("course-first" scope).

### [`course_provenance_diagnostic_v1.json`](course_provenance_diagnostic_v1.json)
- **Contains:** an evidence-limited check of whether the same source audio or speaker identifier appears in more than one course dataset.
- **Fields:** `schema_version`, `master_sha256`, `course_total` (1,520), `scope`, `course_dataset_summaries` (per dataset: clips, source groups, speaker IDs, groups mixing both labels, largest group), `cross_dataset_shared_exact_source_sha`, `cross_dataset_same_speaker_strings`, `cross_dataset_same_audio_basenames`, `limitations`.
- **Shows:** no exact-hash, speaker-string or filename matches across the three course datasets (all three lists are empty). In ASVspoof5, 134 speaker IDs occur with both labels.
- **Limit:** the absence of matches does **not** prove independence; the file itself states that different hashes or names do not prove independence, that ancestry of long recordings and acoustic near-duplicates need separate evidence, and that no source-disjoint or speaker-disjoint split was approved.
- **Used in:** the split documentation (see [`../../split-protocol/`](../../split-protocol/)) and the limitations of the baseline.
- **Status:** preliminary diagnostic.

## 6. Split feasibility

Produced by `audit_voice_split_feasibility_v1.py`. This is a **count-only planning audit**: it checks whether certain evaluation designs could be built from the metadata, **not** a split and not a result (summary status `DESCRIPTIVE_AUDIT_ONLY_NO_SPLIT`, protocol lock `NOT_DONE`).

### [`split_feasibility_by_dataset_v1.csv`](split_feasibility_by_dataset_v1.csv)
- **Contains:** 5 rows (one per dataset; role `course` or `external_conditional`): Real/Fake counts, source groups, known speaker IDs and the size of the groups that would have to stay together if a split respected source groups, or source groups plus speakers.
- **Columns of note:** `source_only_*` and `source_plus_speaker_*` (number of connected components, largest component in clips and as a fraction of the dataset, whether components mix Real and Fake), `speaker_disjoint_claim`.
- **Shows:** for all three course datasets the status is `POTENTIALLY_FEASIBLE_NEEDS_PROVENANCE`; for example M-AILABS has only 4 speaker components of 80 clips each, which limits how finely it can be divided.
- **Status:** supporting analysis (planning input).

### [`split_feasibility_by_generator_v1.csv`](split_feasibility_by_generator_v1.csv)
- **Contains:** 84 rows: one per spoofing system, asking whether that system could be held out entirely (leave-one-system-out).
- **Columns of note:** `fake_system_n`, `source_groups_touched`, `remaining_real`/`remaining_fake`, `source_matched_real_for_system`, `strict_LOSO_status`, `limitation`.
- **Shows:** 72 systems are `COUNT_ONLY_POSSIBLE` and 12 are `BLOCKED_OR_LIMITED`; e.g. the ASVspoof5 systems A09 and A10 have 38 clips each and no source-matched Real controls; their strict status is `BLOCKED_OR_LIMITED` ("counts only; speaker separation, source ancestry, minimum sample size and leakage unresolved").
- **Purpose:** informs the Stage 2 design of unseen-system experiments.
- **Status:** supporting analysis (planning input).

### [`split_feasibility_summary_v1.json`](split_feasibility_summary_v1.json)
- **Contains:** the whole audit in one file.
- **Fields:** `schema_version`, `master_manifest_sha256`, `status`, `scope` (course vs external-conditional datasets), `course_total` (920 Real / 600 Fake / 1,520), `all_data_total` (1,515 / 1,795 / 3,310), `by_dataset`, `by_generator`, `P2_course_only_directions`, `protocol_lock`, `open_gates`.
- **Shows:** both cross-dataset directions (train ASVspoof5 / test CodecFake, and the reverse) have sufficient class counts but `COUNTS_PASS_PROVENANCE_UNKNOWN`; `open_gates` lists what must still be verified (true source ancestry, speaker-ID meaning, near-duplicate independence, external-dataset admission gates).
- **Used in:** EDA Summary ("count-only split audit") and the Stage 2 design.
- **Status:** supporting analysis (planning input); it is **not** the frozen split. The frozen Stage 1 split is documented in [`../../split-protocol/`](../../split-protocol/).

---

## Index of all 16 files

| # | File | Topic | Source script | Status |
|---|---|---|---|---|
| 1 | [`dataset_summary_v1.csv`](dataset_summary_v1.csv) | Metadata | `eda_voice_metadata_v1.py` | Final descriptive |
| 2 | [`generator_distribution_v1.csv`](generator_distribution_v1.csv) | Metadata | `eda_voice_metadata_v1.py` | Final descriptive |
| 3 | [`language_distribution_v1.csv`](language_distribution_v1.csv) | Metadata | `eda_voice_metadata_v1.py` | Final descriptive |
| 4 | [`crop_policies_v1.csv`](crop_policies_v1.csv) | Metadata | `eda_voice_metadata_v1.py` | Final descriptive |
| 5 | [`metadata_eda_v1.json`](metadata_eda_v1.json) | Metadata (master JSON) | `eda_voice_metadata_v1.py` | Final descriptive |
| 6 | [`qa_flags_by_class_v1.csv`](qa_flags_by_class_v1.csv) | Quality assurance | `eda_voice_metadata_v1.py` | Final descriptive |
| 7 | [`qa_flag_codes_v1.csv`](qa_flag_codes_v1.csv) | Quality assurance | `eda_voice_metadata_v1.py` | Supporting |
| 8 | [`acoustic_by_dataset_label_v1.csv`](acoustic_by_dataset_label_v1.csv) | Acoustic | `eda_voice_acoustic_v1.py` | Final descriptive |
| 9 | [`acoustic_summary_v1.json`](acoustic_summary_v1.json) | Acoustic | `eda_voice_acoustic_v1.py` | Final descriptive |
| 10 | [`confounding_univariate_auc_v1.csv`](confounding_univariate_auc_v1.csv) | Confounding | `eda_voice_confounding_v1.py` | Preliminary diagnostic |
| 11 | [`confounding_within_source_v1.csv`](confounding_within_source_v1.csv) | Confounding | `eda_voice_confounding_v1.py` | Preliminary diagnostic |
| 12 | [`confounding_summary_v1.json`](confounding_summary_v1.json) | Confounding | `eda_voice_confounding_v1.py` | Preliminary diagnostic |
| 13 | [`course_provenance_diagnostic_v1.json`](course_provenance_diagnostic_v1.json) | Provenance | `audit_course_provenance_v1.py` | Preliminary diagnostic |
| 14 | [`split_feasibility_by_dataset_v1.csv`](split_feasibility_by_dataset_v1.csv) | Split feasibility | `audit_voice_split_feasibility_v1.py` | Supporting |
| 15 | [`split_feasibility_by_generator_v1.csv`](split_feasibility_by_generator_v1.csv) | Split feasibility | `audit_voice_split_feasibility_v1.py` | Supporting |
| 16 | [`split_feasibility_summary_v1.json`](split_feasibility_summary_v1.json) | Split feasibility | `audit_voice_split_feasibility_v1.py` | Supporting |

Script paths are relative to [`tools/data-prep/`](../../../tools/data-prep/) (`eda/`, `validation/`).
