# Validation, audit and protocol-planning scripts

Copies of the scripts that audited the prepared data, checked split feasibility and produced or planned the splits. They sit in this repository as **documentation of how the research artefacts were produced**.

> **Being in Git does not mean the protocol a script implements is approved, or that the experiment was run.** Read the *Status* column before relying on any script.

All scripts use the Python standard library only. Each takes `--root` (the private data folder; default = the `DATA_DIR` environment variable, else the current directory) and checks the master-manifest SHA-256 `314079ba...c589cb` before doing anything.

## Status legend

| Label | Meaning |
|---|---|
| **Executed (Stage 1)** | Run during Stage 1; its output is part of the evidence in `stage1-review/`. |
| **Planning (Stage 2)** | Read-only diagnostic written to design the Stage 2 protocols (P1 leave-one-generator-out, P2 cross-dataset). Its conclusions are **not** an approved protocol. |
| **Frozen: do not run** | Can write split files or contract entries. The P0 split is frozen; running these against the shared data is not allowed. |
| **Historical** | Served a one-off task that is finished. Kept for provenance only. |

## Scripts

| Script | Status | Purpose | Reads | Writes | Touches Internal Test? |
|---|---|---|---|---|---|
| [`audit_voice_cross_dataset_v1.py`](audit_voice_cross_dataset_v1.py) | Executed (Stage 1) | Metadata overlap/leakage audit across the five datasets (shared hashes, speaker/source IDs). Output: [`../../../stage1-review/eda/supporting/cross_dataset_audit_v1.filtered.txt`](../../../stage1-review/eda/supporting/cross_dataset_audit_v1.filtered.txt) | master manifest | nothing | No |
| [`audit_voice_split_feasibility_v1.py`](audit_voice_split_feasibility_v1.py) | Executed (Stage 1) | Counts which generators/datasets could support held-out evaluation. Output: `stage1-review/eda/tables/split_feasibility_*` | master manifest | with `--write`: three feasibility tables under `eda/` | No (no split is created) |
| [`audit_course_provenance_v1.py`](audit_course_provenance_v1.py) | Executed (Stage 1) | Evidence-limited provenance diagnostic for the course datasets. Output: `course_provenance_diagnostic_v1.json` | master manifest | with `--write`: JSON + CSV under `eda/` | No |
| [`audit_codecfake_source_ancestry_v1.py`](audit_codecfake_source_ancestry_v1.py) | Executed (Stage 1) | Checks that every CodecFake pair traces from its original selection to the crop manifest and master | master manifest, CodecFake pair and crop manifests | nothing | No |
| [`audit_stage1_baseline_split_v1.py`](audit_stage1_baseline_split_v1.py) | Executed (Stage 1) | Audit of the 1,520-clip P0 *candidate* before the freeze | master manifest, `protocol_split_candidates_v1.json` (private; per-role UID lists) | nothing | No (audits the proposal only) |
| [`prepare_stage1_m0_split_v1.py`](prepare_stage1_m0_split_v1.py) | **Frozen: do not run** | Verified and froze the P0 split (`--write` created the split CSVs and contract) | master manifest | with `--write`: split CSVs + contract | **Yes** (assigns the Internal Test role) |
| [`plan_voice_protocol_splits_v1.py`](plan_voice_protocol_splits_v1.py) | **Frozen: do not run** | Deterministic *proposals* for protocol splits (pre-lock), including P1/P2 style train/validation/test roles | master manifest | a new report folder with per-role UID lists | **Yes** (assigns Test roles in its proposals) |
| [`audit_voice_protocol_candidates_v1.py`](audit_voice_protocol_candidates_v1.py) | **Planning (Stage 2)** | Per-generator feasibility of leave-one-generator-out (P1): can held-out fakes be matched with unseen reals without source/speaker overlap? | master manifest | nothing (prints a table) | No. Its "test" means the *held-out generator partition of a hypothetical protocol*, not the Internal Test split |
| [`audit_voice_protocol_feasibility_v2.py`](audit_voice_protocol_feasibility_v2.py) | **Planning (Stage 2)** | Refined version: group-label feasibility using source and speaker connected components (union-find) | master manifest | nothing | No (same remark) |
| [`compare_p1_source_vs_speaker_v1.py`](compare_p1_source_vs_speaker_v1.py) | **Planning (Stage 2)** | CodecFake P1: compares grouping by source only versus source + speaker, and what each costs in clips | master manifest | nothing | No |
| [`audit_stage2_protocol_feasibility_v1.py`](audit_stage2_protocol_feasibility_v1.py) | **Planning (Stage 2)** | Counts-only feasibility of the Stage 2 protocols on the 1,260-clip development pool: repeated grouped CV (P0-CV), P1a/P1b unseen-system holdouts, P2 cross-dataset counts, duplicate and speaker-id overlap, local provenance metadata. Output: [`../../../stage2-design/feasibility/`](../../../stage2-design/feasibility/) | train.csv + validation.csv (via `stage3-results/src/config.py`), master manifest | `OUTPUT_DIR` (git-ignored): per-clip fold assignments (private) and an aggregate summary `.md`/`.json` | **No.** Opens only `train.csv` and `validation.csv`; every row is checked against the development-uid allowlist |
| [`audit_mlaad_retention_plan_v1.py`](audit_mlaad_retention_plan_v1.py) | Historical | Verified the MLAAD-tiny selected sources (SHA-256) and listed the unselected audio that was a *candidate* for later cleanup. **It deletes nothing.** The deletion itself was a separate script that is intentionally not included | master manifest, MLAAD-tiny manifests, MLAAD-tiny `original/` and `fake/` WAVs | nothing | No |

**Exception to the stdlib-only rule:** `audit_stage2_protocol_feasibility_v1.py` needs pandas, numpy and scikit-learn, and reads its paths from `stage3-results/src/config.py` (`DATA_DIR`, `SPLITS_DIR`, `OUTPUT_DIR`) instead of `--root`. Run `python stage3-results/src/check_data.py` first. It was executed on 2026-12-19; its aggregate output and the protocol decisions it supports are in [`../../../stage2-design/`](../../../stage2-design/).

## What the Stage 2 planning scripts established (and did not)

Their results were summarised in [`../../../stage1-review/eda/supporting/voice_eda_stage1_synthesis_v1.md`](../../../stage1-review/eda/supporting/voice_eda_stage1_synthesis_v1.md) (section 6) and in the split-feasibility tables. In short: on counts alone CodecFake is a promising P1 candidate (3 codecs x 100 pairs); ASVspoof 5 cannot support source-matched leave-one-system-out with the current Real clips; PhonemeDF would need a different source allocation; MLAAD-tiny lacks verified speakers. The earlier decision was `NO PROTOCOL LOCK`; that was superseded on 2026-12-19 by the Stage 2 Evaluation Contract v1.0 (`../../../stage2-design/evaluation-contract.en.md`).

## Safety rules

- Scripts marked *Planning* and *Executed* are read-only unless started with `--write`; do not use `--write` on the shared research data without agreement from both authors.
- Never run the two *Frozen* scripts; they handle Internal Test role assignments.
- None of these scripts trains a model or reads model scores.
- The four planning/historical scripts added on 2026-11-28 were copied from the private workspace with one change: the `--root` default is the `DATA_DIR` environment variable instead of `.`. Their logic is byte-for-byte the original. Their docstrings still say "Run from Recordings: ... `_integration/scripts/validation/...`"; that is the original location, see [`../SCRIPT_MAP.md`](../SCRIPT_MAP.md).
- The scripts were syntax-checked (`python -m py_compile`) but were **not executed** while preparing this repository.

## Typical (read-only) invocation

```bash
export DATA_DIR=/absolute/path/to/Recordings
python tools/data-prep/validation/audit_voice_protocol_feasibility_v2.py
```
