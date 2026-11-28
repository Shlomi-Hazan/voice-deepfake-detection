> **Supporting document - HISTORICAL (verbatim copy).** The body below is unchanged; only this notice was added. Section 7 ("Remaining gates") is outdated.
> Copied from the private research workspace (`Recordings/_integration/`) on 2026-11-28. Not a Stage 1 submission file.
> Written on 2026-11-15/16, **before** the P0 split was frozen and before M0 was run; wherever this text says a split or baseline is "pending", the current state is in [`../../split-protocol/CURRENT_SPLIT_STATUS.md`](../../split-protocol/CURRENT_SPLIT_STATUS.md) and [`../../results/m0/README.md`](../../results/m0/README.md).

# Stage 1 — Voice Deepfake Detection: Integrated EDA and Split-Feasibility Report

**Project:** Fake or Real: Voice Deepfake Detection  
**Researchers:** Shlomi Hazan and Maayan Adler  
**Status:** Evidence-based EDA synthesis, **not yet a locked split or final Stage 1 submission**  
**Framework:** Document B v2.4.1, §§5, 6, 11 and 13.1–13.4  
**Prepared:** 2026-11-15

## 1. Scope, source integrity, and inclusion policy

The assembled and audited working collection comprises **3,310 four-second, 16-kHz, mono PCM16 WAV files**, containing **1,515 Real** and **1,795 Fake** clips from five datasets. The course-required core contains **1,520** clips (920 Real, 600 Fake): ASVspoof5, CodecFake and M-AILABS. MLAAD-tiny and PhonemeDF are **conditional external candidates**, not automatically admitted to course-model training or test protocols; Document B admission gates G1–G7 still apply.

| Dataset | Role | Real | Fake | Total | Source groups | Known speaker identities | Important limitation |
|---|---|---:|---:|---:|---:|---:|---|
| ASVspoof5 | Course | 300 | 300 | 600 | 600 | 466 | No verified Real/Fake parent-recording pairs |
| CodecFake | Course | 300 | 300 | 600 | 300 | 97 | Paired sources; cross-dataset identities unverified |
| M-AILABS | Course | 320 | 0 | 320 | 320 | 4 | Real-only; no standalone EER |
| MLAAD-tiny | Conditional external | 395 | 395 | 790 | 395 | 0 verified | All 790 speaker IDs missing in master |
| PhonemeDF | Conditional external | 200 | 800 | 1,000 | 200 | 23 | One Real plus four system versions per source |
| **Total** | | **1,515** | **1,795** | **3,310** | | | |

All WAV files were checked against the master and verified as four seconds, 16 kHz mono PCM16 (64,000 samples). The master manifest contains 3,310 unique UIDs, and no byte-identical duplicate cropped WAVs. A cross-dataset audit found no shared exact source or cropped audio hashes, but **hash non-overlap does not establish speaker, content, longer-recording, or pretraining independence**.

**Reproducibility:** `_integration/manifests/master_manifest_v1.csv`, SHA-256 `314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb`.

## 2. Metadata distributions and selection limitations

- ASVspoof5: eight spoof attacks A09–A16, each represented by 37–38 examples; no confirmed parent-recording match between spoof and Real.
- CodecFake: `dac`, `funcodec` and `speech_tokenizer`, each 100 matched Real/Fake pairs.
- M-AILABS: Real-only, four known speakers, 80 clips per speaker in this selected sample (four speaker-connected components of 80 according to split audit).
- MLAAD-tiny: 69 generator labels, generally only five or ten clips per system. **The count is not evidence of 69 usable independent held-out experiments**; missing verified speaker IDs and small per-system sample sizes limit claims.
- PhonemeDF: four systems (`ChatterboxVC`, `MeloTTS`, `StarGANVC`, `XTTSv2`), 200 examples per system, sharing 200 five-member source families.

QA flags are **dataset-specific** and cannot be directly ranked across sources. PhonemeDF includes three manually confirmed center crops with excessive silence that were retained consistently with the documented crop policy, rather than selectively recropped. All five datasets were cropped to uniform format; CodecFake uses paired-center cropping, while other datasets use independent-center policies. These distinct crop policies are themselves possible sources of variation and must be recorded.

## 3. Uniform acoustic measurements

Acoustic measurements were computed across all 3,310 WAVs with a common 20-ms non-overlapping window and an RMS activity threshold of 0.01. This threshold identifies **energy activity**, not verified speech activity or VAD.

| Dataset | Real median RMS | Fake median RMS | Real active windows | Fake active windows | Near-full-scale Real/Fake files |
|---|---:|---:|---:|---:|---|
| ASVspoof5 | 0.1070 | 0.1171 | 75.5% | 85.0% | 89 / 112 |
| CodecFake | 0.0562 | 0.0551 | 56.0% | 55.8% | 3 / 4 |
| M-AILABS | 0.0477 | — | 65.2% | — | 0 / — |
| MLAAD-tiny | 0.0470 | 0.0670 | 68.5% | 72.0% | 0 / 18 |
| PhonemeDF | 0.0508 | 0.0906 | 69.0% | 78.5% | 2 / 36 |

**Interpretation:** CodecFake shows similar central energy and activity for the two classes, whereas MLAAD-tiny and PhonemeDF show larger class-level energy differences. A file containing samples near full-scale is **not proof of clipping**. Whole-dataset medians may reflect differences in composition; paired analysis helps, but does not resolve all confounders.

Artifacts: `acoustic_per_file_v1.csv` (SHA-256 `4f49f5e2345328c2c807c1152f54ba8806ca47183da9c5ee50c10e98f294647e`), `acoustic_by_dataset_label_v1.csv` (`c907e7bb386947986177edc865ec7ebb6fb2a149c55c560d282228655faf1c07`), and `acoustic_summary_v1.json` (`3044e95525d3b4151c19faf7f8417ff289990155ba2692c63b5527a1020478da`).

## 4. Listening and spectrograms — exploratory qualitative evidence

Twelve audio clips were heuristically selected from five datasets; they are **not a random or statistically representative sample**. Selection log SHA-256: `e27126f07a5ed9777a9ab1bed5b32face1ee4f6064000a23ea6f12ab09113a28`.

| Dataset | User-reported listening observation | Spectrogram-level finding | Qualification |
|---|---|---|---|
| ASVspoof5 | Audible artifacts/distortion | Visually different distributions of harmonic and broadband energy | Real and Fake are unpaired; content and speaker differ |
| CodecFake | Pronunciation, timing or intonation differences | Closely resembling broad harmonic and pause structures with local spectral differences | A source match does not guarantee sample/phoneme alignment |
| M-AILABS | Real reference only | Harmonic/voiced structure and variable high-frequency energy | No corresponding Fake or generalizability claim |
| MLAAD-tiny | Pronunciation, timing or intonation differences | Distinct energy/harmonic distributions across intervals | Independent crops and unverified alignment |
| PhonemeDF | Several kinds of audible differences | Four systems exhibit heterogeneous example-specific harmonic, texture and energy patterns | Do not treat an individual example as a system-wide fingerprint |

The figures use 16-kHz signals, STFT FFT=512, hop=128, a 0–8 kHz axis, and a common plotted -100 to 0 dBFS range. **The images alone cannot establish causal synthesis artifacts or phoneme timing errors.** See the separate detailed `voice_eda_spectrogram_analysis_v1.md` and the five PNGs in `listening_spectrograms_v1`.

## 5. Descriptive feature–label separation and shortcut risks

The confounding audit ranked univariate features **on the observed samples**, choosing the better feature direction; these numbers are **not held-out model scores** and should not be compared as if they were out-of-sample AUC.

| Dataset | Highest-ranked feature | Descriptive AUC_best | Direction for higher Fake tendency |
|---|---|---:|---|
| ASVspoof5 | `active_energy_pct` | 0.669 | Higher activity |
| CodecFake | `zero_sample_pct` | 0.540 | Lower zero percentage |
| MLAAD-tiny | `rms` | 0.704 | Higher RMS |
| PhonemeDF | `window_rms_std` | 0.811 | Higher RMS-window variability |

These patterns identify **candidate shortcuts**, particularly for PhonemeDF and MLAAD-tiny, but do not show that an eventual model uses them. Dataset identity also correlates with labels because M-AILABS is Real-only and PhonemeDF is 80% Fake. Countermeasures in Document B include source-controlled splits, per-dataset reporting, consistent transformation policies and later shortcut probes, where feasible. No extra acoustic-only classifier was trained during the EDA.

Artifacts: `confounding_univariate_auc_v1.csv` (`de7d7f01da8fc993ece8193f0bca080acca9a40cc74ce10bc4925c562724501f`), `confounding_within_source_v1.csv` (`e4b987af6e681a5aaf8f007de2b8ac5c83a7090046733789915c228b8425b4ab`), `confounding_summary_v1.json` (`6af9194dabbb07792443c23207837288421a4a3554f82d269799c47964671ef8`).

## 6. Split feasibility — diagnostic, not protocol approval

The read-only and write-mode feasibility checks both returned `PASS_SPLIT_FEASIBILITY_DESCRIPTIVE`. This establishes that the script completed its **descriptive counting and candidate grouping**, not that any strict split satisfies all independence criteria.

| Dataset | Speaker/source unit observations | Generator-holdout count-only candidates | Conclusion |
|---|---|---|---|
| ASVspoof5 | 600 source components; 466 candidate source+speaker components | 0/8 with matched Real after naive source exclusion | Strict source-matched LOSO **not demonstrated by this check**; alternative Real controls need independent justification |
| CodecFake | 300 source pairs; 97 candidate speaker components | 3/3 (`dac`, `funcodec`, `speech_tokenizer`), 100 Real + 100 Fake in held-out candidate per system | Promising P1 candidates **on counts alone**; speaker independence and cross-source ancestry remain unverified |
| M-AILABS | Four speakers; Real-only | N/A | Report Real-only recall/FAR under a threshold determined elsewhere; no standalone EER |
| MLAAD-tiny | 395 pairs; all 790 rows lack verified speaker identity | 69/69 by counts, typically 5–10 per system | External conditional; no valid speaker-disjoint/adequate-size claim from these counts |
| PhonemeDF | 200 source families, 23 speaker components | 0/4 in naive full-system holdout, since every source has all four systems | A strict protocol needs different source allocation and cannot reuse derivatives across partitions |

### P2 — course-only cross-dataset evaluation

The proposed source-only directions each have **300 Real / 300 Fake in train-source dataset and 300 Real / 300 Fake in target dataset**:
- ASVspoof5 → CodecFake.
- CodecFake → ASVspoof5.

Both were marked **`PROVENANCE UNKNOWN`**: neither exact hash uniqueness nor namespaced speaker identifiers prove the required independence. Document B places P2 at high priority, but no Test samples should be used to select the model, the parameters or the primary direction.

**Decision:** **`NO PROTOCOL LOCK`**. In accordance with Document B §6.7, primary-protocol selection (P1 strict if verified, otherwise P2 when viable, otherwise P0 grouped) must occur **before model-score exposure**, with a documented fallback if strict independence cannot be established. No finalized Train/Validation/Test manifests were created by this audit.

Artifacts: `split_feasibility_by_dataset_v1.csv` (`c7d978fcf16d4c21e2469e3b148fbc850a46f6c025810937e2f22e9a9a5ab74f`); `split_feasibility_by_generator_v1.csv` (`d11af3f009e4cc2ac10a846ac6838cfaa995678c4d75199c6b47a44aa9a0017c`); `split_feasibility_summary_v1.json` (`d60ffbd18c6a2c3cac2025d3485c44c987f86226bd6ebd6f26519b22d216f580`).

## 7. Remaining gates before M0 / final Stage 1 completion

1. **Provenance and unknowns:** produce an explicit unresolved-source/identity ledger, checking available file lineage and speaker/source relations across the *course* datasets; classify evidence as verified, unverified or known limitation, never silently upgrading `UNKNOWN` to `PASS`. External candidates keep G1–G7 status separate.
2. **Splits and evaluation governance:** choose and write the evaluation contract using the §6.7 hierarchy; construct and validate grouped Train/Validation/(reserved) Test manifests using known derivative and speaker connections. Check class counts and source overlap and preserve hash evidence.
3. **EER tests:** unit-test EER sign, ties, edge cases and single-class inputs before accepting any model score.
4. **M0 baseline:** implement MFCC (initial proposal 20 coefficients, ~25-ms frame, ~10-ms hop, mean/std pooling) + `StandardScaler` on Train only + Logistic Regression; report the first genuine EER, a Validation-threshold confusion matrix, model config/seed/package versions, and a reproducible notebook. No M1/M2/M3 or new acoustic-only learning arm is required for Stage 1.
5. **Deliverable packaging:** turn this integrated EDA into the required Stage 1 concise submission with literature review (already prepared) and M0 evidence, figures and notebook. Do not describe the report as final until these dependencies and the remaining source/feature diagnostics are either completed or explicitly declared as limitations.

### Evidential limits

This EDA provides verified file-format and distribution statistics, exploratory listening/spectrogram comparisons, and descriptive split feasibility. It does **not** establish that different dataset names imply different speakers or sources, that a specific synthesizer causes any observed acoustic pattern, that every external license gate has passed, or that a trained model has any particular EER.
