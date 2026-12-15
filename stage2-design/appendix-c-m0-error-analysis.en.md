# Document B — Appendix C: Evaluation Additions from the M0 Error Analysis

**Researchers:** Shlomi Hazan & Maayan Adler  
**Attached to:** [Document B v2.5](research-synthesis-blueprint.en.md)  
**Date:** December 14, 2026  
**Status:** Post-hoc addendum, written **after** inspecting M0's errors ([Stage 1 error analysis](../stage1-review/error-analysis/README.md), December 7, 2026; Train + Validation only, Internal Test not opened). It is kept separate so that Document B still shows what was planned in advance; its pre-registered plan (H1–H5, the §6.7 primary endpoint, the §8.1 model matrix) is **unchanged**.  
**Precedence:** the metrics in C.2 are **mandatory reporting for every model from M1 onward**. For protocols, splits and the primary endpoint, Document B governs.

## C.1 Findings → post-hoc hypotheses → where they are tested

M0 reference values: 5-fold speaker-grouped cross-validation (CV) over the 1,260 Train + Validation clips under P0, thresholds set on the training folds only.

| ID | Finding in M0 | Post-hoc hypothesis | Tested by | Document B |
|---|---|---|---|---|
| PH1 | CodecFake: 80% of Real/Fake pairs (203/255) got the same decision; removing each speaker's mean cut EER 36% → 29% (diagnostic) | Speaker and recording traits outweigh forgery evidence | Pair metrics (C.2) for M1 and M2 vs M0 | §11.2 source-matched probe |
| PH2 | A12: 81% of fakes missed (26/32). A12-only LR / SVM / RF: AUC 0.41 / 0.53 / 0.50 | Representation limit: mean/std MFCC lacks A12 evidence | M1 vs M0 and M2 vs M0, classifier fixed (LR) | H1, H1b, §8.3–8.4 |
| PH3 | A16: 48% missed (14/29), yet an A16-only detector reaches AUC 0.97 | Classifier limit: one linear boundary for all systems | Optional ablation **M0-NL** (same MFCC, RBF SVM on all systems); M3 vs M2 | H2, §8.5 |
| PH4 | M-AILABS, one narrator: 21/40 flagged in one book, 1/40 in another | Recording conditions shift Real scores | Matched transformations; Real Recall per book | §10, §11.2 |

## C.2 Additional reporting for every model (M1 onward)

Same procedure as the M0 reference, reported alongside the §7 metrics.

| Metric | M0 reference (CV) | Desired |
|---|---|---|
| CodecFake pairs with the same decision | 80% (203/255) | ↓ |
| CodecFake pairs where the Fake scores above its Real source | 87% | ↑ |
| A12 fakes missed | 81% (26/32) | ↓ |
| A16 fakes missed | 48% (14/29) | ↓ |
| CodecFake: fakes missed / Real flagged | 45% (115/255) / 39% (100/255) | ↓ / ↓ |
| CodecFake fakes missed, per codec: speech_tokenizer / dac / funcodec | 60% / 42% / 33% (of 85 each) | ↓ |
| M-AILABS Real flagged as Fake, per book | elizabeth_klett: 21/40 (Jane Eyre) vs 1/40 (Wives and Daughters) | ↓, smaller gap |

Across 30 additional random splits, M0 missed 78–84% of A12, 34–48% of A16 and 47–61% of speech_tokenizer fakes; a change inside these ranges is not evidence of improvement.

## C.3 Comparison rules

1. **One change at a time.** M1 vs M0 and M2 vs M0 change only the representation (LR fixed). M3 vs M2 and M0-NL vs M0 change only the classifier. A difference between M3 and M0 cannot be attributed to either component alone.
2. **Labelling.** PH1–PH4 are marked as post-hoc in every report. They do not replace H1–H5 or the primary endpoint.
3. **Scope.** All 11 spoofing systems appear in both Train and Validation under P0. These metrics therefore describe known systems only; claims about unseen systems require P1/P2.
4. **Speaker centering is not a method:** it needs the speaker's identity and several of their clips.

## C.4 Cautions

- **`codec_condition` is not a codec.** In the ASVspoof5 manifests, `codec_condition` (AC1–AC3) is `ATTACK_TAG`, the attacker adaptation condition, not audio compression. Do not use it as a codec variable (e.g., §10.2 arm A1).
- **Small samples.** A12 has 32 clips and A16 has 29; same-speaker clips are not independent, and the follow-up tests are not corrected for multiple comparisons. Report every percentage with its count.
- **Still open:** low-frequency energy (the follow-up script has a ±6 dB check below 300 Hz) and continuous sound or noise. Gender was not statistically supported.
