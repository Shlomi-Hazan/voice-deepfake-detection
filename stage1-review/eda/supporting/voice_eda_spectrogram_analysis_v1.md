> **Supporting document - HISTORICAL (verbatim copy).** The body is unchanged; only this notice was added. The five PNG figures and `selection_v1.csv` it refers to are **not** in the repository (they carry clip identifiers); see `README.md` in this folder.
> Copied from the private research workspace (`Recordings/_integration/`) on 2026-11-28. Not a Stage 1 submission file.
> Written on 2026-11-15/16, **before** the P0 split was frozen and before M0 was run; wherever this text says a split or baseline is "pending", the current state is in [`../../split-protocol/CURRENT_SPLIT_STATUS.md`](../../split-protocol/CURRENT_SPLIT_STATUS.md) and [`../../results/m0/README.md`](../../results/m0/README.md).

# Voice Deepfake Detection — Qualitative Listening and Spectrogram Analysis (v1)

## Scope and reproducibility

- Data: 12 selected four-second excerpts from five datasets. Selection was heuristic (near median real RMS, avoiding QA flags), **not statistically representative**.
- Source mapping: `selection_v1.csv` (selection SHA-256 recorded in notebook output: `e27126f07a5ed9777a9ab1bed5b32face1ee4f6064000a23ea6f12ab09113a28`).
- Figures: `asvspoof5_spectrogram_v1.png`, `codecfake_spectrogram_v1.png`, `m_ailabs_spectrogram_v1.png`, `mlaad_tiny_spectrogram_v1.png`, `phonemedf_spectrogram_v1.png`.
- Display: STFT FFT=512, hop=128, 16-kHz audio; nominal frequency-bin spacing 31.25 Hz, frame hop 8 ms, analysis window 32 ms; 0–8 kHz frequency axis and a common displayed dBFS color range from -100 to 0.
- Spectrograms reflect magnitude vs time/frequency. They do **not** directly reveal pronunciation correctness, intent, or the causal mechanism of synthesis artifacts.
- Paired source IDs do not establish temporal or phoneme alignment. ASVspoof5 excerpts are unpaired; M-AILABS is real-only.

## Listening observations (user-reported)

| Dataset | Observation | Scope |
|---|---|---|
| ASVspoof5 | Audible distortion/artifacts | One real and one A14 fake from *different* sources |
| CodecFake | Differences in pronunciation, timing or intonation | One speech_tokenizer real/fake source pair |
| MLAAD-tiny | Differences in pronunciation, timing or intonation | One Kokoro real/fake source pair |
| PhonemeDF | Several kinds of audible differences | One real source and four synthetic variants |
| M-AILABS | No comparative fake recording available | One real reference |

These are category-level impressions; no speaker-blind controlled listening experiment was performed. They must not be generalized to all recordings within each dataset.

## Visual observations and interpretation

### ASVspoof5
The real sample shows voiced harmonic stacks interspersed with broadband energy bursts and pauses. The A14 spoof shows a different distribution of voiced/unvoiced regions and diffuse broadband energy in several intervals. The user's distortion observation is compatible with visible structural differences but the different content and sources prevent causal attribution to spoofing. No claim of frequency-specific A14 artifacts is established.

### CodecFake
The real and speech_tokenizer-generated excerpts show closely resembling voiced intervals, pauses, vertical transients and harmonic patterns at similar times. There are differences in local harmonic prominence and spectral texture. Whole-dataset median RMS levels are also closely matched (0.0562 vs 0.0551). The user's observation of timing/pronunciation/intonation differences suggests subtler cues; the image alone cannot prove a specific phonetic or prosodic discrepancy.

### M-AILABS
The real-only sample contains clear harmonic stacks, transitions across voiced sections, and stretches of reduced high-frequency energy. It provides a descriptive reference only, not a comparison or typicality estimate. M-AILABS being exclusively bonafide in the assembled collection is a substantial potential dataset-origin confound.

### MLAAD-tiny
The real and Kokoro samples show distinct temporal distributions of voiced harmonics and pauses; the real sample includes several prominent rising/falling harmonic tracks, while the synthetic sample has a more broken-up distribution in some regions. Since crops are not guaranteed aligned, different time positions cannot be attributed to erroneous pronunciation or synthesis alone. The user heard prosodic/intonation-type differences.

### PhonemeDF
Five variants of a common source show heterogeneous harmonic detail, broadband energy and low-energy intervals. MeloTTS has particularly visible sustained harmonic bands; XTTSv2 shows noticeably different temporal energy concentrations; ChatterboxVC and StarGANVC share some broad structural characteristics with the real example while differing in texture and intensity. These are **example-specific** observations, not generator fingerprints established across a sample. The source variants are not guaranteed phoneme-aligned.

## Relationship to quantitative acoustic EDA

Dataset-level medians from the uniform full-sample analysis:

| Dataset | Real median RMS | Fake median RMS | Real median active windows | Fake median active windows |
|---|---:|---:|---:|---:|
| ASVspoof5 | 0.1070 | 0.1171 | 75.5% | 85.0% |
| CodecFake | 0.0562 | 0.0551 | 56.0% | 55.8% |
| M-AILABS | 0.0477 | n/a | 65.2% | n/a |
| MLAAD-tiny | 0.0470 | 0.0670 | 68.5% | 72.0% |
| PhonemeDF | 0.0508 | 0.0906 | 69.0% | 78.5% |

This establishes measurable dataset/class differences. It does not prove that any classifier is exploiting them. The uniform energy-activity detector uses an RMS threshold of 0.01 on 20-ms windows; this is not a speech activity detector.

## Potential confounds and safeguards

1. **Dataset identity vs label:** M-AILABS contains real only; PhonemeDF contains 80% spoof. Report per-dataset results and paired/balanced subsets, not just pooled accuracy.
2. **Signal level / silence:** RMS, near-full-scale and low-energy segments differ across datasets. Compare a simple energy-only baseline; run train/evaluation with consistent, leakage-safe level-normalization sensitivity analyses.
3. **Source sharing:** Keep entire CodecFake and MLAAD source pairs and entire PhonemeDF five-way families in a single split. Identical SHA-256 checks do not eliminate perceptual near-duplicates.
4. **Speakers:** MLAAD speaker IDs were not verified in the integrated manifest; do not claim speaker-disjoint evaluation there without additional provenance verification.
5. **Spectral conclusions:** Examine additional predetermined examples and report effect distributions before making claims about any generator-specific spectral signature.
6. **Unaligned audio:** Do not interpret same-time differences as corresponding phoneme differences without forced alignment or another validated procedure.

## Next steps

1. Preserve this report and the five figure PNGs alongside the listening notes, retaining original selection IDs and SHA checks.
2. Review a second small, prespecified listening sample, preferably blinded to class, with specific per-file observations.
3. Compute a common spectral-feature summary for the full 3,310 files (e.g., spectral centroid, rolloff, flatness, high-band energy), then compare within each dataset and label.
4. Complete the confound assessment and define grouped train/validation/test partitions only after checking speaker/source provenance and appropriate evaluation protocols.

**Interpretive limit:** This analysis describes visual patterns and the user's perceptual impressions; it is not a causal validation of voice forgery cues, nor a performance evaluation of an anti-spoofing model.
