# Fake or Real: Stage 2 Experimental Design

**Shlomi Hazan & Maayan Adler** · Advanced Topics in Machine Learning, HIT · December 2026

## 1. Research question and hypotheses

**Question.** How do the speech representation and the learning paradigm affect detection of synthetic speech, and above all its generalisation to spoofing systems and datasets unseen in training?

**Motivation.** Our MFCC + LR baseline (M0) reached 30.0% Validation EER but 44.4% on CodecFake, near chance; it gave the same decision to both clips of 80% of CodecFake pairs and missed 81% of A12 fakes. M-AILABS is Real-only, so a model can learn "audiobook = real".

**Hypotheses** (tested on the primary endpoint, P1a):

- **H1:** frozen wav2vec 2.0 + LR (M2) has a lower EER than M0: SSL features capture generation artefacts that MFCC statistics miss.
- **H1b:** CQCC + LR (M1) differs from M0.
- **H2:** a One-Class SVM trained on Real only (M3), on the M2 features, generalises better than M2 to unseen attacks (a comparison of paradigms, not only classifiers).
- **H5 (descriptive):** errors concentrate in specific systems and sources.

*M0 results were seen before this design, so the protocol (Evaluation Contract v1.0, with SHA-256-pinned seeds and folds) is committed before M1 and deviations are logged. The M0 error-analysis hypotheses PH1–PH4 (Appendix C) are tracked as post-hoc.*

## 2. Approaches beyond the baseline

| ID | Model | Role |
|---|---|---|
| M0 | 20 MFCC (mean + std) + LR | Baseline, all protocols |
| M1 | CQCC (mean + std) + LR | Classical alternative (H1b) |
| M2 | Frozen wav2vec 2.0 Base (avg. layers 1–12) + LR | Pretrained representation (H1) |
| M3 | M2 features + One-Class SVM, Real only | Learning paradigm (H2) |
| M4 | Frozen WavLM Base+ (same rule) + LR | Second SSL representation |
| M5–7 | Alt. pooling; AASIST-L / Deep SVDD; fusion | Extensions, if time allows |

M2/M3 features (mean + std pooling) are fixed in advance, without Fake labels; LR is tuned by inner grouped CV (equal budget), M3 on Real only. External data (MLAAD, PhonemeDF) is a conditional experiment after the core, in training only.

## 3. Evaluation protocol

**Data and grouping.** Development uses the 1,260 Train + Validation clips of our frozen split; the 260-clip internal test stays sealed. Clips are grouped by speaker and source-recording components; no group crosses a split.

- **P0-CV (model selection):** grouped 5-fold CV, stratified by dataset, label and system, 3 pre-registered seeds. It resembles the competition test, so the competition model is chosen here.
- **P1a (primary research endpoint):** each CodecFake codec is held out in turn, crossed with 5 speaker-grouped folds, so each fake is scored, against its own Real source, by a model that saw neither its codec nor its speaker. Endpoint: mean EER over the 3 codecs.
- **P1b (secondary):** leave one ASVspoof 5 system (A09–A16) out, speaker-grouped; only 29–36 fakes per system.
- **P2:** train on ASVspoof 5, test on CodecFake, and the reverse, without M-AILABS. We report the target EER and error rates under the transferred source threshold. ASVspoof 5 speakers are anonymous, so dataset independence cannot be fully verified.
- **P3 (optional):** robustness to signal perturbations (noise, codec compression).

**Metrics.** EER overall (competition metric) and on ASVspoof 5 + CodecFake only; per dataset; miss rate per system with counts; M-AILABS false alarms per book; dominant error type.

**Thresholds and statistics.** Thresholds come from training folds only (Real only for M3); scores are aligned to each fold's threshold before pooling. Models are compared by ΔEER on the same clips with a 95% paired group-bootstrap CI: below 0 supports, including 0 is inconclusive, above 0 contradicts (for the two-sided H1b, excluding 0 either way supports it). Negative results are reported.

**Ablations and controls** (on M2, under P0-CV and P1a): an energy/silence feature model as a shortcut floor; silence trimming and loudness normalisation as two separate ablations; training without M-AILABS; a layer-wise EER curve; mean vs mean + std pooling.

**Internal test.** Opened once, after all models are frozen; the chosen model is then refit on all 1,520 clips before the competition test.

## 4. Risks and mitigations

- **Speaker/source leakage:** component-grouped splits everywhere; a development-uid allowlist in code.
- **Dataset shortcut** (M-AILABS is Real-only): EER and training without it; false alarms per book.
- **Energy/silence cues** (EDA AUC 0.67, ASVspoof 5): trivial-feature control; silence/loudness ablations.
- **Few samples** (29–36 fakes per system; 3 narrators): counts and bootstrap CIs; P1b is secondary.
