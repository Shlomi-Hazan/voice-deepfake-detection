# Stage 2 Evaluation Contract (v1.0)

**Researchers:** Shlomi Hazan & Maayan Adler · **Course:** Advanced Topics in Machine Learning, HIT
**Date:** December 19, 2026 · **Status:** `PRIMARY_PROTOCOL_LOCKED`. Committed **before** any model other than M0 is trained or scored.
**Precedence:** This contract governs every Stage 3 experiment. Where it is silent, [Document B v2.5](research-synthesis-blueprint.en.md) applies. Any later change is recorded in §12 as a `protocol_deviation`, with its reason and its effect on inference.
**Evidence:** The decisions below rest on the read-only feasibility audit [`audit_stage2_protocol_feasibility_v1.py`](../tools/data-prep/validation/audit_stage2_protocol_feasibility_v1.py), whose aggregate summary is in [`feasibility/`](feasibility/). That audit ran on counts only, with no features, models or scores.

> **Timing note.** M0 Validation results and the M0 error analysis ([Appendix C](appendix-c-m0-error-analysis.en.md)) were seen before this contract was written. The contract is therefore prospective from M1 onward, not for M0. PH1–PH4 remain marked as post-hoc.

---

## 1. Data pools

| Pool | Content | Use |
|---|---|---|
| **Development pool** | P0 Train + Validation: **1,260 clips**. ASVspoof5 255 Real / 255 Fake; CodecFake 255 Real / 255 Fake; M-AILABS 240 Real (3 narrators) | All Stage 3 fitting, tuning, selection and research protocols |
| **Internal Test** | P0 Test: 260 clips | Sealed; see §7 |
| **External** (MLAAD-tiny, PhonemeDF) | Not in the pool | Conditional experiment only; see §10 |

- Code loads clips only through an **allowlist** of the 1,260 development uids. Any uid outside it raises an error. Stage 3 code never opens `test.csv` before §7.
- **Grouping unit:** the connected components over `dataset|speaker_id` and `dataset|source_group_id`. The pool has 376 ASVspoof5 components, 73 CodecFake components and 3 M-AILABS components. A component is never split across a train/evaluation boundary in any protocol.
- Convention: `label 1 = Fake`, and a higher score means more likely fake. For LR the score is `decision_function` (log-odds). For One-Class SVM it is `spoof_score = -decision_function`.

## 2. Roles of the protocols

| Role | Protocol |
|---|---|
| Model selection for the competition | **P0-CV** (§3) |
| Primary research endpoint (H1, H1b, H2) | **P1a**: CodecFake, unseen codec (§4) |
| Secondary research protocols | P1b: ASVspoof5, unseen system; P2: cross-dataset (§§4–5) |
| Confirmation | Internal Test, opened once (§7) |
| Optional | P3, signal perturbation (Document B §6.5); only if time allows |

No research protocol is used to choose a model, a hyperparameter, a layer or a threshold.

## 3. P0-CV: grouped internal evaluation

- `StratifiedGroupKFold(n_splits=5, shuffle=True)` on the development pool. Groups are the components; the stratum is `dataset + label + generator`.
- **Three repeats with pre-registered seeds** 20261219, 20261220 and 20261221. Their fold assignments are pinned by SHA-256 in §11. The pairwise ARI between repeats is 0.04–0.06, so the three partitions really differ.
- **Known limits:** 8 of the 15 folds contain no M-AILABS clips, and fold sizes range from 180 to 379 clips. Every fold contains all 11 generators, with at least 2 fakes each.
- **Metric:** the out-of-fold scores of the 1,260 clips are first aligned (§6.2) and then pooled into **one EER per repeat**. The reported value is the mean over the three repeats, with each repeat also shown. As a sensitivity analysis, the mean and SD of the per-fold EER are reported too.

## 4. P1: unseen spoofing systems

**P1a: CodecFake, speaker × codec (primary).** The 73 CodecFake components are split into 5 grouped folds (seed 20261219). For fold *k* and held-out codec *c*:

- **Train:** the other two codecs' Real/Fake pairs from components **not** in fold *k*, plus all ASVspoof5 and M-AILABS development clips.
- **Evaluate:** codec *c* pairs from components **in** fold *k*.

Pooled over *k*, each of the 85 pairs of every codec (255 pairs in total) is scored exactly once, by a model that saw neither its codec nor its speaker. The strict holdout variant was rejected before any model was fitted, because removing the test speakers deleted 64–71% of the CodecFake training data.

- **Endpoint:** the EER of each codec on its aligned, pooled 85 Real + 85 Fake scores. The **primary research endpoint** is the equal-weight mean over the 3 codecs.

**P1b: ASVspoof5, leave-one-system-out (secondary).** ASVspoof5 components are split into 5 grouped folds (seed 20261219). For fold *k* and system *s*:

- **Train:** ASVspoof5 clips not in fold *k*, excluding the fakes of *s*, plus all CodecFake and M-AILABS development clips.
- **Evaluate:** the Real clips in fold *k* and the fakes of *s* in fold *k*.

Each system has 29–36 fakes in total. Per-system EER is reported **with counts and CIs only** and is not interpreted on its own. The summary is the equal-weight mean over the 8 systems.

ASVspoof5 is never weighted above CodecFake merely because it has more systems: P1a and P1b are reported separately.

## 5. P2: cross-dataset

- **Directions:** ASVspoof5 → CodecFake and CodecFake → ASVspoof5. Each trains on the 255 Real / 255 Fake development clips of the source dataset **without M-AILABS** and is evaluated on the 255 / 255 development clips of the target dataset.
- **Two measurements:**
    - **Target EER**, which is threshold-free and shows whether separation survives the shift.
    - **Fixed-threshold transfer:** the threshold is set by inner CV on the source, then the miss rate and false-alarm rate are measured on the target.
- **M-AILABS false alarms:** each P2 model is also scored on the 240 M-AILABS clips at its source threshold.
- **Documented limitation:** no `audio_sha256` or `speaker_id` is shared between datasets. However, ASVspoof5 Real carries only anonymous speaker codes, so reader overlap with M-AILABS, which may also derive from LibriVox, cannot be ruled out. No claim of full independence between datasets is made.

## 6. Metrics, thresholds and score alignment

### 6.1 Reported for every model

- EER on the full evaluation set (the competition metric).
- EER on ASVspoof5 + CodecFake only.
- EER per dataset.
- Miss rate per generator, with counts.
- M-AILABS false-alarm rate per narrator and book.
- The miss/false-alarm balance, i.e. which error type dominates.
- All Appendix C §C.2 metrics.

ROC-AUC is reported as a secondary metric.

### 6.2 Thresholds and alignment

All thresholds are set on **training data of the same fold only**:

| Model type | Threshold τ |
|---|---|
| Binary (LR) | The EER point of an inner grouped 5-fold CV on the training part of the fold |
| One-Class (OC-Pure) | A Real-only rule: the 95th percentile of `spoof_score` of Real clips held out in an inner grouped CV on the training Real (target false-alarm rate 5%) |

- **Alignment before pooling:** each fold's scores are transformed to `s − τ_fold`. After the transform, 0 is that model's own pre-set decision point in every fold. Raw scores of separately trained models are never pooled.
- Alignment equalises each model's decision point, not necessarily its score scale. **Sensitivity analysis:** every pooled EER is also computed after dividing the aligned scores by the IQR of the Real training scores of the same fold (`(s − τ_fold) / IQR_fold`, Real-only for every model type). If a conclusion of §9 changes between the two methods, this is reported.
- Miss and false-alarm rates are always measured at the aligned threshold 0, never at a threshold fitted on the evaluation fold.
- An EER-point threshold on the evaluation data may appear only in explicitly labelled descriptive error analysis.

## 7. Internal Test governance

1. After all §8–§9 experiments, and after the §10 external-data experiments have finished or been cancelled, the competition model is selected (§9.3). It is frozen together with all core configurations, committed and tagged `pre-internal-test`.
2. The Internal Test is opened **once**. Every core model, trained on the 1,260-clip development pool, is scored on its 260 clips with the §6 metrics and the thresholds from §6.2. The results are confirmatory. Nothing (model, configuration or threshold) changes afterwards.
3. **Final refit:** the selected competition configuration is retrained on all 1,520 clips, with its threshold rule re-applied on that training data. The model is tagged `final-model` before the course test set is released. There is no retraining after release (CLAUDE.md §4).
4. After the refit, the Internal Test is no longer independent for the refitted model. This is reported explicitly.

## 8. Models

| ID | Representation | Classifier | Role |
|---|---|---|---|
| M0 | 20 MFCC, mean + std (40-d), as in Stage 1 | LR | Reference; re-run under every protocol. The official Stage 1 numbers stay unchanged |
| M1 | CQCC, mean + std | LR | Core; H1b |
| M2 | Frozen `facebook/wav2vec2-base`; **fixed representation:** mean of transformer layers 1–12, then mean + std pooling over time | LR | Core; H1 |
| M3 | **Exactly the M2 representation** | One-Class SVM (RBF), OC-Pure | Core; H2 |
| M4 | Frozen `microsoft/wavlm-base-plus`, same fixed rule as M2 | LR | Planned; second SSL representation |
| M2+ / M4+ | As M2 / M4, but the layer is chosen by labelled inner CV | LR | Competition candidates only; not used for H1 or H2 |

- **Fixed representation.** The M2/M3/M4 representation is set here, without any selection by Fake labels (Document B §8.4–8.5). The checkpoint revision hash, processor and library versions are recorded at extraction time.
- **Tuning.**
    - **LR:** `C ∈ {0.01, 0.1, 1, 10}` via inner grouped CV on the training part, with the same budget for M0, M1, M2 and M4.
    - **OC-Pure:** fixed in advance, `nu = 0.05` and `gamma = "scale"` computed on training Real only. The scaler is fit on training Real only. No Fake label is used anywhere in the M3 chain.
- **Not committed:** M5 to M7 (AASIST-L, Deep SVDD, fusion, ensemble). The pooling question of M5 becomes ablation A6.
- **Embeddings.** Embeddings are computed once and cached locally (never committed). The cache key is `clip hash + checkpoint revision + feature config`.

## 9. Comparisons, decision rule and ablations

### 9.1 Pre-registered comparisons

Each comparison changes one component and is run on the same folds.

| Comparison | What changes | Hypothesis | Protocol |
|---|---|---|---|
| M2 vs M0 | MFCC → SSL | **H1 (primary)** | P1a |
| M1 vs M0 | MFCC → CQCC | H1b | P1a |
| M3 vs M2 | Binary → One-Class (the label budget changes too) | H2 | P1a |
| M4 vs M2 | wav2vec 2.0 → WavLM. Pretraining data and architecture also differ, so this does not isolate the training method | Descriptive | All |

All models are also reported on P0-CV, P1b and P2 as descriptive results.

### 9.2 Decision rule

- **Statistic:** ΔEER = EER(new) − EER(reference) on the same clips.
- **CI:** a 95% percentile CI from a **paired group bootstrap** with B = 2,000, resampling components within dataset.
- **Reading the CI (directional hypotheses H1, H2):** an interval entirely below 0 is evidence for the hypothesis; an interval that includes 0 is inconclusive; an interval entirely above 0 is evidence against it.
- **Reading the CI (two-sided hypothesis H1b):** an interval that excludes 0 in either direction supports H1b, and the direction (M1 better or worse than M0) is reported; an interval that includes 0 is inconclusive.
- **Scope:** the rule is applied only to the §9.1 primary protocol. No hypothesis is declared supported on a single fold or on a protocol chosen after the fact.
- **Negative results** are reported as results.

### 9.3 Competition-model selection

- **Eligible models:** M0–M4, M2+/M4+, and any DC1–DC3 variant whose external data passed the §10 admission gates. All are judged by the same P0-CV rule.
- **Rule:** select the lowest mean pooled P0-CV EER.
- **Tie-break:** if the paired CI against the runner-up includes 0, prefer the model with the lower EER on ASVspoof5 + CodecFake only, which relies less on M-AILABS.

### 9.4 Ablations and controls

These run on M2 with its fixed representation, under P0-CV and P1a, and are reported with paired CIs against M2.

| ID | Ablation | Question |
|---|---|---|
| A1 | Trivial-feature control: the EDA energy/silence features (RMS, active-energy %, longest low-energy run, window RMS mean/SD, crest factor, zero-sample %) + LR | How far do non-forgery cues get? This is the shortcut floor |
| A2 | Leading/trailing silence trimmed (energy VAD with a pre-set threshold) before M2 | Sensitivity to silence |
| A3 | Loudness normalisation (active-speech RMS set to a fixed level) before M2. Kept separate from A2 so the cause of any change is identifiable | Sensitivity to level |
| A4 | M2 trained without M-AILABS; reports EER on ASVspoof5 + CodecFake and M-AILABS false alarms per book | Dataset-identity shortcut |
| A5 | Layer-wise curve: M2 with a single layer *l* = 1…12 | Which layers carry forgery evidence (descriptive) |
| A6 | Mean vs mean + std pooling | Aggregation |
| A7 | Optional: M0-NL (MFCC + RBF SVM) | PH3, linear-boundary limit |

A large change under A2–A4 shows sensitivity to that factor. It does not by itself prove that a shortcut was learned.

## 10. External data: conditional, after the core

- **Order:** these runs start only after §9.1 is complete.
- **Base model:** chosen between M2 and M4 by P0-CV, **before** any external-data result is seen.
- **Experiments:** DC0 (core only, which is the existing core run under identical settings), DC1 (+MLAAD-tiny), DC2 (+PhonemeDF) and DC3 (+both), with equal external budgets (Document B §9.9).
- **Rules:**
    - External clips enter **training folds only** and never any evaluation set.
    - Folds, tuning, thresholds and metrics are identical to the core runs.
    - The decision rule is that of §9.2, on P1a and P1b, and P0-CV is also reported. If an external mix improves P1 but worsens P0-CV, the competition model stays without it and the generalisation gain is reported as a research finding.
    - **P2 with external data** (source dataset + external clips) is labelled `P2-ext`. It is reported separately and never replaces the original single-source P2 results.
- **E0–E5** run only after DC0–DC3, and only if time allows.
- **Admission:** subject to Document B gates G1–G7. MLAAD-tiny has no verified speaker identities, which is a documented limitation.
- **Stop point:** there is no fixed date. The researchers decide whether to run or drop the external-data experiments according to the Stage 3 submission schedule. Two conditions keep this decision valid:
    - it is taken **before any DC1–DC3 result is seen**, and recorded with its date in §12;
    - it is taken in any case before the competition model is selected and before the Internal Test is opened (§7).

    If the experiments are dropped, the report says so.

## 11. Pinned artefacts

| Object | SHA-256 |
|---|---|
| P0-CV repeat 0 (seed 20261219) fold assignment | `c6f91207008c8aaa7484d676db99c3042245b3ffbcf9952cf3f0704d44c90f8d` |
| P0-CV repeat 1 (seed 20261220) fold assignment | `6f686c76683bd896f81d454bc40561c3936e9c0acea374405841e631a39de35e` |
| P0-CV repeat 2 (seed 20261221) fold assignment | `abe2f32bef5e65b817c8de572436bd171ea58076753f8114014d42e3cdff1cdd` |
| P1a (CodecFake speaker × codec, seed 20261219) fold assignment, 510 CodecFake clips | `4dd725ab9a9d03bb43aad02ffeb867340cc34210f13e113fa0741138940a7426` |
| P1b (ASVspoof5 leave-one-system-out, seed 20261219) fold assignment, 510 ASVspoof5 clips | `3d5a86627dbd17b8b3fa24e90a0f1e46a9721b0aae66d787f705d360f04710a3` |
| P0 split files and master manifest | As in [`stage1_m0_split_contract_v1.json`](../stage1-review/split-protocol/stage1_m0_split_contract_v1.json) |

The P1a and P1b fold assignments are generated from seed 20261219 by the audit script logic. Their hashes are pinned above, in the first Stage 3 commit, before any model is scored on them. All pinned assignments are serialized as the audit serialized them: UTF-8 text, header `uid,fold`, one line per clip, LF line endings, sorted by uid (the two clips of a CodecFake pair carry the pair's fold). The hash is the SHA-256 of that file.

**Provenance.** The assignments were generated with Python 3.13.5, numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1 and scipy 1.15.3. They reproduce only under those library versions, or by loading the frozen assignment files and verifying their SHA-256: in the Stage 3 experiment environment (numpy 2.4.6, pandas 3.1.1, scikit-learn 1.9.1) the same generator yields different folds, and the cause has not been isolated to a single library. Stage 3 code compares every assignment with the hash above and refuses one that does not match. The hashes are mirrored in `stage3-results/configs/protocol_hashes.json`.

## 12. Deviations log

| Date | Section | Change | Reason | Effect on inference |
|---|---|---|---|---|
| 2026-12-19 | §11 | Added the P1a and P1b assignment hashes; recorded the library versions that generated all five assignments, and that they reproduce only under those versions or from the frozen files | S3.01 found that fold generation depends on the library versions | None. No methodological change: the pinned assignments are exactly those produced by the audit logic |
| 2026-12-19 | §6.2, §8 | Inner-CV seeds: the contract registers outer seeds only. Each inner 5-fold grouped split (`StratifiedGroupKFold`, groups = components) uses a seed derived deterministically from the protocol and task name (first 8 hex digits of the SHA-256 of `inner\|<protocol>\|<task>`, mod 2^31). Inner assignments are not hash-pinned; each run records their SHA-256, seeds and the scikit-learn version | S3.01 implementation: the contract gives no inner-CV seed rule | None, clarification where the contract was silent or ambiguous, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §8 | Hyperparameter selection: C is chosen by the lowest pooled out-of-fold EER of the inner CV on the training part; ties go to the smaller C | S3.01 implementation: the contract fixes the grid and the inner CV but not the selection metric or tie rule | None, clarification where the contract was silent or ambiguous, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §6.2 | Binary-model threshold: the EER point of the inner-CV out-of-fold scores of the selected setting, computed on the outer-training data of the same fold only | S3.01 implementation: the contract states the rule for thresholds, not the score set it is computed on | None, clarification where the contract was silent or ambiguous, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §6.2 | IQR sensitivity: the IQR of the inner-CV out-of-fold scores of the Real training clips of the same fold | S3.01 implementation: "Real training scores of the same fold" can mean in-sample or out-of-fold scores; out-of-fold scores are used for consistency with the threshold | None, clarification where the contract was silent or ambiguous, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §9.2 | Bootstrap seed: 20261219 (the primary seed), B = 2000 | S3.01 implementation: the contract gives B but no bootstrap seed | None, clarification where the contract was silent or ambiguous, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §6.1 | M-AILABS book: derived from the source file name (prefix before `_<number>_f<number>.wav`), because the pool has no book column. Used for analysis and reporting only, never for training, splitting or thresholds; no file names or per-clip values are committed | S3.01 implementation: the contract asks for per-book false alarms without naming the source of the book | None, clarification where the contract was silent or ambiguous, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §8 (M1) | CQCC frequency axis: fmax 8 kHz, 9 octaves, fmin = 8000/2^9 = 15.625 Hz, B = 96 bins per octave (864 bins), hop 128 samples = 8 ms (501 frames per 4 s clip). Source: literature (Todisco et al. 2017; read from the public EURECOM preprint text, not verified against the PDF) | S3.02a: the contract names CQCC but gives no parameters | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §8 (M1) | CQCC transform: `librosa.vqt` (librosa 0.11.0) with filter_scale=1, gamma=None (= 228.7·α_librosa ≈ 1.651 Hz), tuning=0, norm=1, sparsity=0.01, window hann, scale=True, pad_mode constant, res_type soxr_hq. Rationale: the paper defines Q = 1/(2^(1/B) − 1) and N_k = fs·Q/f_k; librosa's Q at filter_scale=1 (1/α ≈ 138.5) matches it within 0.4%, and with γ = 0 the lowest window equals the paper's N_k (8.86 s). The paper adds γ following Schörkhuber et al. (2014), Γ = 228.7·(2^(1/B) − 2^(−1/B)), so that bandwidths follow a constant fraction of the ERB, and gives no γ-modified window formula; the same ERB rule is applied with librosa's α, preserving the ERB-proportional form. Windows: 9,070 / 3,806 / 271 samples (0.567 / 0.238 / 0.017 s) for the lowest / middle / highest bin; the highest filter reaches 7,986 Hz < Nyquist. Sources: Q, N_k and the Γ rule literature (read from the public EURECOM preprint text, not verified against the PDF); the mapping onto librosa's α own choice; the toolbox-internal window convention unverified | S3.02a: the paper's γ does not map directly onto librosa's bandwidth definition | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §8 (M1) | Blocker and decision: the mapping that assumes N = fs / (alpha_paper * f + gamma_paper), derived from the formula as relayed (the toolbox's own window convention is unverified) (filter_scale = α_librosa/α_paper ≈ 0.5, γ ≈ 1.651 Hz) makes the highest bin's filter exceed Nyquist in librosa (cutoff 8,029 Hz). Options rejected: 863 bins with that mapping; a custom VQT filterbank. γ = 3.30 Hz (the paper's value inserted directly) is not used. Adopted: 864 bins, filter_scale=1, gamma=None (row above) | S3.02a: technical infeasibility found on synthetic signals; decided on the paper's stated Q and window definition, not on performance | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §8 (M1) | CQCC cepstrum: log power ln(\|X\|² + 1e-10) (log: literature; ε: own choice); uniform resampling with d = 16 samples in the first octave, step fmin/16 ≈ 0.977 Hz, grid restricted to [lowest, highest CQT centre] with no extrapolation (8,118 points), cubic spline (not-a-knot, scipy CubicSpline along frequency) (d and spline: read from the public EURECOM preprint text, not verified against the PDF); the polyphase anti-aliasing filter the paper applies before the spline is not used (own choice); DCT-II, orthonormal (own choice); coefficients C0..C19 (literature: "19 + C0") | S3.02a: the contract names CQCC but gives no parameters | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §8 (M1) | CQCC features and model: static coefficients only, no Δ/ΔΔ (own choice, as M0); mean + std over frames (ddof = 0), 40-d float32 (contract §8); audio loaded at 16 kHz mono with no other preprocessing (own choice, as M0); LR with the same C grid, inner grouped CV, selection metric and threshold rule as M0 (contract §8). The extractor is documented as a Python CQCC implementation adapted from Todisco et al. (2017), not an exact reproduction (transform implementation, γ mapping, interpolation, normalisation and coefficient configuration differ) | S3.02a: the contract names CQCC but gives no parameters | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §8 (M1) | Document B §8.3 says CQCC values not yet chosen "will be settled on Validation". The contract takes precedence: every CQCC parameter is fixed a priori. No course-data label, score, fold result or detection performance was used; CQCC parameters were fixed using synthetic signals only; the M1 smoke tests on course data (labelled smoke, pipeline checks only) were run after the parameters were frozen, and no detection-performance number from them was inspected or used | S3.02a: conflict between Document B §8.3 and the a-priori rule | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §9.2 | Table-level paired bootstrap: rows matched on (protocol, group, task, subset, uid) with label, dataset and component checked; unique components resampled with replacement within dataset once per replicate and shared by all units and both models; the endpoint (equal-weight mean over units of pooled EER) is recomputed per replicate; a replicate in which any unit is undefined for either model is dropped from the endpoint CI and counted; per-unit ΔEER CIs use the replicates in which that unit is defined; a CI is undefined with fewer than 2 valid replicates and marked unreliable when more than 5% of replicates are invalid. Applies to aligned and IQR-normalised scores and to the ASVspoof5 + CodecFake-only comparison; for P2 the directions are reported separately and their mean is descriptive; the auxiliary P2 M-AILABS rows never enter the EER endpoint | S3.02a: §9.2 defines ΔEER on one score vector, while the endpoints are means over units | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-19 | §3–§5 | Expected per-unit coverage for a complete protocol result: P0-CV 1,260 clips per repeat (5 tasks); P1a 170 clips per codec (5 tasks); P1b 255 Real clips per system (5 tasks); P2 510 clips per direction (1 task). Smoke-labelled or incomplete tables are never treated as protocol results | S3.02a: the comparison code must refuse partial tables | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M2) | M2 checkpoint: `facebook/wav2vec2-base` (pretrained only; not the ASR-fine-tuned `-960h`), Hugging Face revision `0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8` (the repository's main branch). Only `config.json`, `preprocessor_config.json` and `pytorch_model.bin` are read, each verified against a pinned SHA-256 at load; loaded with `local_files_only=True` from the user's Hugging Face cache outside the repository, no remote code, no token. The revision has no safetensors file (only unmerged conversion pull requests), so the official `pytorch_model.bin` is used, loaded by transformers 5.27.1 with torch's weights-only loader. Model class `Wav2Vec2Model`; the pretraining heads (quantizer, projections) are not loaded | S3.02b: §8 names the checkpoint and requires the revision to be recorded, but fixes neither the revision nor the files | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M2) | M2 input and normalisation: `librosa.load(sr=16000, mono=True)`; every clip must be exactly 64,000 samples (verified: all 1,260 development clips are 64,000 samples at 16 kHz mono), nothing is padded or truncated. The only normalisation is the checkpoint processor's per-clip zero mean and unit variance (`Wav2Vec2FeatureExtractor`, `do_normalize=True`) (literature / checkpoint default). No attention mask (the checkpoint has `return_attention_mask=false` and `feat_extract_norm="group"`, and the clips are unpadded). No VAD, trimming, augmentation or loudness normalisation | S3.02b: Document B §8.4 asks for these to be recorded; the contract does not fix them | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M2) | M2 layers: the model runs in `eval()` under `torch.inference_mode()` with every parameter frozen, and with `apply_spec_augment=False`, `mask_time_prob=0`, `mask_feature_prob=0`, `layerdrop=0` set explicitly in the config. Of the 13 hidden states, `hidden_states[0]` (input to the first Transformer layer) is excluded and `hidden_states[1:13]` (Transformer layers 1–12) are averaged elementwise with equal weights (199 × 768 per clip) | S3.02b: §8 says "mean of transformer layers 1–12" without the indexing, the weights or the masking settings | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M2) | M2 pooling: mean and population standard deviation (ddof = 0) over the 199 frames of the layer average (not the average of per-layer statistics), concatenated [mean, std] into a 1,536-d float32 vector. M3 uses exactly these cached features | S3.02b: §8 says "mean + std pooling over time" without the order of operations, ddof or dimension | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M2) | M2 runtime policy, on technical grounds only: CPU float32 is the reference and the default for reported results; Apple MPS would be used only if it agreed with CPU on synthetic signals, was deterministic, and CPU extraction of the 1,260 development clips took more than 60 minutes (this threshold was stated before measuring; the agreement tolerance, 1e-4 maximum absolute difference, was written down after the first measurement and does not affect the decision). Measured: MPS agreed within 2.0e-5 and was deterministic, but CPU extraction took about 3 minutes, so MPS is not used. 4 torch threads, batch size 1, `torch.use_deterministic_algorithms(True)`; batch-size independence verified on synthetic audio. Device, platform, threads, batch size, inference dtype, checkpoint revision and file hashes, library versions (torch, transformers, huggingface_hub, librosa, soxr, soundfile, numpy) and an implementation version are part of the feature-cache key and every run's `config.json`, so devices or versions never share a cache entry. After the first M2 smoke run the platform was added to the cache key and an assertion was added that the model sits on the configured device; these changes affect cache identity only, the feature values were bit-identical (matrix SHA-256 eaaa3c63…1f55), and the smoke runs were repeated under the final key. | S3.02b: Document B §8.4 asks for device and batch size to be documented; the contract does not fix them | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M2) | M2 classifier: the shared `BinaryLR` unchanged (StandardScaler inside the model, fitted on the training part of each fold only; LogisticRegression `max_iter=2000`, `random_state=42`), `C ∈ {0.01, 0.1, 1, 10}`, the same inner grouped CV, selection metric, tie rule and threshold rule as M0/M1. The M2 smoke runs raised no ConvergenceWarning. All M2 settings above were fixed from the contract, Document B, the checkpoint's documentation and synthetic signals; the M2 smoke tests on course data (labelled smoke, pipeline checks only) ran after they were frozen, and no course-data label, score, fold result or detection-performance number was inspected or used | S3.02b: the contract fixes the grid and budget, not the remaining LR settings for M2 | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M3) | M3 Real-only training rule: within each outer task, labels are used only to select the Real training rows; no Fake clip, Fake label or Fake feature reaches the scaler, the One-Class SVM fit, the inner CV, τ, the IQR or any hyperparameter. The outer protocol construction (folds, train/evaluation membership) is the frozen one shared by all models and is unchanged. Tested on synthetic data: with the outer task fixed, changing the Fake training features, removing the Fake training rows or changing their generator metadata leaves the fitted scaler, SVM, τ, IQR and evaluation scores bit-identical; every fit receives Real training rows only. In P2 the training Real is the source dataset's 255 Real clips (no M-AILABS, §5). Run records keep the outer-training size, its Real count and the number of rows actually fitted (equal to the Real count) | S3.02c: §8 states "no Fake label is used anywhere in the M3 chain" without the mechanics | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M3) | M3 scaler: `StandardScaler` (scikit-learn defaults: with_mean, with_std) inside the model, refitted on exactly the Real rows of each fit: the four Real training inner folds for every inner model, and all Real training clips of the outer task for the final model. It never sees evaluation clips or Fake rows | S3.02c: §8 says the scaler is fit on training Real only, not at which level of the inner CV | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M3) | M3 classifier: `sklearn.svm.OneClassSVM` with kernel `rbf`, `nu = 0.05`, `gamma = "scale"` (contract §8), and every other parameter at the scikit-learn 1.9.1 default: `tol = 1e-3`, `shrinking = True`, `cache_size = 200` (MB), `max_iter = -1` (no iteration limit), `degree = 3` and `coef0 = 0` (unused by the RBF kernel); the same defaults hold in scikit-learn 1.6.1. `gamma = "scale"` is computed by scikit-learn as 1 / (n_features · Var(X)) on the standardised Real rows of each fit, which gives 1/1536 ≈ 6.51e-4 for the M2 features (observed in every smoke task). spoof_score = −decision_function (§1). No grid, no tuning, no EER-based selection; the run metadata records the fixed setting and all estimator parameters | S3.02c: §8 fixes `nu`, `gamma` and the kernel but not the remaining library settings | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §6.2 (M3) | M3 threshold: τ = `np.quantile(s, 0.95, method="linear")` (numpy 2.4.6; linear interpolation, the numpy default) of the pooled held-out Real inner-CV spoof scores. At least ceil(1 / (1 − 0.95)) = 20 Real out-of-fold scores are required; with fewer, τ is undefined, the engine stops with the reason and the task is not scored (Document B §8.5 stop rule: the non-feasibility is documented, the rule is not changed). The rule targets about 5% false alarms on the inner-out-of-fold Real training-score distribution; it does not guarantee a 5% false-alarm rate on unseen evaluation data | S3.02c: §6.2 names the 95th percentile but not the quantile method or a minimum sample size | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §6.2 (M3) | M3 inner CV for the threshold: the same 5-fold `StratifiedGroupKFold(shuffle=True)` with components as groups and the same seed rule as M0–M2 (2026-12-19 row), applied to the Real training clips only, stratified by dataset (every row is Real). Each inner model (scaler + One-Class SVM) is fitted on the Real clips of four inner folds and scores the held-out Real fold; the five held-out sets are pooled for τ and for the IQR (2026-12-19 IQR row). The final model is fitted on all Real training clips of the outer task; aligned = raw − τ, decisions at aligned ≥ 0 | S3.02c: §6.2 asks for an inner grouped CV on the training Real without the stratification or the refit rule | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §6.2, §8 (M3) | M-AILABS Real clips in M3: wherever a protocol's training part contains them (P0-CV, P1a, P1b), they are Real training clips like any other: they enter the scaler, the SVM and the pooled out-of-fold scores with equal weight per clip; there is no per-dataset weighting and no per-dataset threshold. With at most three components (one to three in a training part), the grouped inner CV holds out whole narrators, so an M-AILABS out-of-fold score comes from an inner model trained on the remaining narrators, or on no M-AILABS clip when the training part holds one narrator. Each run records, per dataset, the count, median and IQR of the Real out-of-fold scores next to τ and the pooled IQR as threshold diagnostics; these are descriptive statistics of Real-only training-side scores, do not change the rule and are not used for any choice | S3.02c: M-AILABS is Real-only with three components, so its role in the Real-only chain needed stating | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M3) | M3 features: M3 is registered with the M2 extractor, so it resolves to the same feature-cache key (`f099afd9f952930e` in the experiment environment on the reference machine) and the same 1,260 × 1,536 float32 matrix (SHA-256 eaaa3c63…1f55). M3 never extracts features: it requires a complete, consistent M2 cache entry and stops otherwise; on another machine that entry is produced by the M2 extraction (`stage3 --model M2`) | S3.02c: §8 says "exactly the M2 representation"; the cache sharing makes this mechanical | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M3) | All M3 settings above were fixed from the contract, Document B §8.5, the scikit-learn documentation and synthetic data before the M3 smoke tests. The M3 smoke tests on course data (labelled smoke, pipeline checks only) inspected only fit counts, out-of-fold counts, τ, the IQR, the fitted gamma and, per dataset, the count, median and IQR of the Real out-of-fold scores (threshold diagnostics: descriptive statistics of Real-only training-side scores); no evaluation score, fold result or detection-performance number was inspected or used. The per-dataset diagnostics were added after the first M3 smoke run at the reviewer's request, and the smoke runs were repeated; no setting or rule was changed after seeing them | S3.02c: record of how the M3 settings were fixed | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M4) | M4 checkpoint: `microsoft/wavlm-base-plus`, Hugging Face revision `4c66d4806a428f2e922ccfa1a962776e232d487b` (the repository's main and only branch). Only `config.json`, `preprocessor_config.json` and `pytorch_model.bin` are read, each verified against a pinned SHA-256 at load (values in `stage3-results/src/features.py`); loaded with `local_files_only=True` from the user's Hugging Face cache outside the repository, no remote code, no token. The revision has no safetensors file, so the official `pytorch_model.bin` is used, loaded by transformers 5.27.1 with torch's weights-only loader. Model class `WavLMModel`; no missing or mismatched keys; the file's `masked_spec_embed` (used only for masking, which is off) is not loaded. The model card has no licence metadata; the two upstream licence sources, and the fact that the question is unresolved, are recorded in `stage3-results/EXTERNAL_SOURCES.md` | S3.02d: §8 names the checkpoint and requires the revision to be recorded, but fixes neither the revision nor the files | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M4) | M4 input and processor, read from the pinned files and not copied from wav2vec 2.0: `preprocessor_config.json` gives `Wav2Vec2FeatureExtractor` with `do_normalize=false`, `return_attention_mask=true`, `sampling_rate=16000`, `feature_size=1`, `padding_value=0.0`. Following the M2 rule (the checkpoint processor's normalisation only), the processor output equals the `librosa.load(sr=16000, mono=True)` waveform; no normalisation is added. Every clip must be exactly 64,000 samples, nothing is padded or truncated. No attention mask is passed: the clips are unpadded and run one per forward pass, and on synthetic audio the hidden states with an all-ones mask are bit-identical to those without. `config.json` gives `feat_extract_norm="group"`, `do_stable_layer_norm=false`, 12 layers, 768 dimensions, `num_buckets=320` (`max_bucket_distance` is absent and takes the transformers default, 800); these are checked at load. The pinned config has `apply_spec_augment=true`, `mask_time_prob=0.05` and `layerdrop=0.05`; as for M2 they are overridden to `apply_spec_augment=False`, `mask_time_prob=0`, `mask_feature_prob=0`, `layerdrop=0`. No VAD, trimming, augmentation or loudness normalisation | S3.02d: §8 says "same fixed rule as M2" but does not say whether the processor settings follow M2 or the M4 checkpoint | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M4) | M4 layers, pooling, runtime and classifier copied unchanged from the M2 rows above: `eval()` under `torch.inference_mode()`, every parameter frozen (0 trainable parameters); 13 hidden states of 1 × 199 × 768, `hidden_states[0]` excluded and `hidden_states[1:13]` averaged with equal weights; mean and population standard deviation (ddof = 0) over the 199 frames of that average, concatenated into a 1,536-d float32 vector by the same shared function as M2; CPU float32 (the M2 reference policy; MPS not evaluated for M4), 4 torch threads, batch size 1, `torch.use_deterministic_algorithms(True)`; the shared `BinaryLR` (StandardScaler inside the model, `max_iter=2000`, `random_state=42`), `C ∈ {0.01, 0.1, 1, 10}`, the same inner grouped CV, selection metric, tie rule and threshold rule (EER point of the inner out-of-fold scores) as M0–M2. M4 therefore differs from M2 only in the pretrained network and its processor setting. M4 vs M2 stays the descriptive §9.1 comparison of two pretrained representations under one downstream pipeline; architecture, pretraining data and objective differ, so it does not isolate the pretraining method | S3.02d: §8 fixes "same fixed rule as M2" and the LR budget, not the remaining details for M4 | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §8 (M4) | M4 cache and freeze record: the extractor `wavlm_base_plus_l1-12avg_mean_std` has its own feature-cache key, the SHA-256 of its name and full configuration (model id, revision, file hashes, model class, config overrides, processor settings, architecture fields, audio rule, layers, pooling, dimension, dtypes, device, platform, torch threads, batch size, deterministic flag, implementation version, and the torch, transformers, huggingface_hub, librosa, soxr, soundfile and numpy versions): `51ee5cb58788c308` in the experiment environment on the reference machine, a separate cache file from M2 (`f099afd9f952930e`, unchanged). The M0–M3 keys, run_ids, `config.json` contents (git block excluded), scores and thresholds were verified unchanged against main. All M4 settings above were fixed from the contract, the pinned checkpoint files and synthetic signals, and committed (commit `390de11`, 2026-12-21 17:08:27 +02:00) before the first M4 smoke run on course development data (started 17:08:35). Before the commit, M4 code ran only on synthetic signals and the pinned checkpoint files. The last check before the commit was the full test suite with `DATA_DIR` set (17:07:22–17:08:18). In it, only the existing split tests (`test_splits.TestRealData`) read course data: the development-pool metadata files and the frozen assignment files, no audio. No test extracted, loaded or ran M4 on any course clip. The M4 smoke tests (labelled smoke, pipeline checks only) inspected only run completion, shapes, counts, warnings and determinism: two independent cold extractions gave the same 1,260 × 1,536 float32 matrix (SHA-256 66f287f9…ae78). No course-data label, score, fold result or detection-performance number was inspected or used, and no setting was changed afterwards | S3.02d: Document B §8.4 asks for the representation to be recorded; the contract does not fix the cache identity or the M4 freeze order | None, clarification where the contract was silent, decided before any real experiment was run (smoke tests excluded) |
| 2026-12-21 | §6.1 (corrects the 2026-12-19 M-AILABS book row) | M-AILABS book: the book is the text before the first `_<number>_` in the source file name. The 2026-12-19 rule (remove the suffix `_<number>_f<number>.wav`) does not match the one book whose names carry two extra tokens between the chapter number and the frame index (`<book>_<chapter>_<token>_<token>_f<frame>.wav`), so each of its 16 development clips became a book of its own. Under the corrected rule the 240 development M-AILABS clips form 9 books (4 of 40 clips, 5 of 16); the other 8 books keep the same clips and the same names. Implemented in `evaluation.book_of`, with synthetic regression tests | Found in the S3.03 descriptive per-book tables, after the S3.03 results had been seen. The corrected rule was derived from the file names and the data-preparation quota rule only (80 clips per narrator, split equally across that narrator's books), not from any score | None. A post-run reporting correction of the descriptive per-book false-alarm tables (§6.1, and A4 in §9.4) only. The book never enters training, splitting, components, stratification, thresholds, the bootstrap or any EER endpoint. No run was repeated and no score, threshold or endpoint changed: the S3.03 bundles stay unchanged, and the corrected per-book tables are recomputed from their saved scores. No file names or per-clip values are committed |
| 2026-12-21 | §8 (M3), Document B §8.5 | M3 degenerate scores, for the §8.5 stop clause. An M3 outer task has degenerate scores if any of these holds: (D1) a raw score, an aligned score or τ is non-finite; (D2) constant or near-constant scores: the evaluation raw scores take fewer than 2 distinct values, or one exact value is shared by more than 50% of the evaluation clips; (D3) collapsed score variance: the standard deviation of the evaluation raw scores, or the saved IQR of the Real training out-of-fold scores, is below 1e-9; (D4) failed fit: the saved fit record is missing, reports no support vectors, or a gamma that is non-finite or not positive. Not enough independent Real (the other §8.5 condition) means fewer than 20 held-out Real inner-CV scores, the minimum of the 2026-12-21 M3 threshold row. A protocol's M3 scores are degenerate if any of its tasks is. Every criterion is technical and uses no label, EER, ROC-AUC, miss or false-alarm value; performance below chance is not degeneracy | Document B §8.5 requires non-feasibility to be documented when the scores are degenerate, but does not define degenerate scores | None on any model, score or endpoint. Written on 2026-12-21, after the S3.03 results (including the M3 EER, ROC-AUC, τ and IQR ranges) had been seen and before this check was computed; the criteria do not depend on any EER or AUC value. If a criterion holds, what §8.5 implies is reported before it is applied, and the M3 results are reported in full either way |
| 2026-12-21 | §6.1, Document B §3.3 (H2) | Real recall, a descriptive metric: for every model and protocol unit, the fraction of Real evaluation clips whose aligned score is below 0 (the model's own pre-set threshold), that is 1 − the false-alarm rate at the fixed threshold, with its counts. Reported per unit, per dataset and as the equal-weight mean over units, and separately for the auxiliary P2 M-AILABS set, which is never pooled with the endpoint sets. Computed from the saved aligned scores with `metrics.rate` | Document B's H2 row asks for Real recall on a new Real source; the contract lists the miss/false-alarm balance but not Real recall | None. Descriptive, with no decision; a re-expression of the §6.1 false-alarm rates. Written after the S3.03 results had been seen and before this metric was computed |
