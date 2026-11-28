# Script map: private workspace to repository

Full per-script inventory with decisions (72 scripts): [`SCRIPT_COVERAGE.md`](SCRIPT_COVERAGE.md). What the cleanup/migration logs recorded and the step-by-step reproducibility chain: [`PROVENANCE_SUMMARY.md`](PROVENANCE_SUMMARY.md).

The private workspace (`Recordings/`) is the original home of these scripts. Docstrings inside the copies still use the original paths ("Run from Recordings: `_integration/scripts/...`"). Use this table to find the copy.

| Original location (under `Recordings/`) | Repository location | Difference from the original |
|---|---|---|
| `_integration/scripts/preparation/build_voice_master_manifest_v2.py` | `tools/data-prep/manifest/` | `--root` default = `DATA_DIR`; shim removed |
| `_integration/scripts/eda/eda_voice_{metadata,acoustic,confounding,listen_spectrogram}_v1.py` | `tools/data-prep/eda/` | same |
| `_integration/scripts/validation/audit_voice_cross_dataset_v1.py`, `audit_voice_split_feasibility_v1.py`, `audit_course_provenance_v1.py`, `audit_codecfake_source_ancestry_v1.py`, `audit_stage1_baseline_split_v1.py`, `plan_voice_protocol_splits_v1.py`, `prepare_stage1_m0_split_v1.py` | `tools/data-prep/validation/` | same |
| `_integration/scripts/validation/audit_voice_protocol_candidates_v1.py`, `audit_voice_protocol_feasibility_v2.py`, `compare_p1_source_vs_speaker_v1.py`, `audit_mlaad_retention_plan_v1.py` | `tools/data-prep/validation/` | only `--root` default = `DATA_DIR` (3 changed lines each) |
| `<Dataset>/{scripts,Scripts}/{preparation,validation}/*.py` (17 files) | `tools/data-prep/dataset-prep/<dataset>/` | verbatim, except `repair_asvspoof5_short.py`: its four hard-coded rejected-clip IDs are read from a private file (`ASVSPOOF5_BAD_IDS_FILE`) |
| `_integration/scripts/tests/test_voice_eer_v1.py` (EER function) | `stage3-results/src/eer.py` + `stage3-results/tests/test_eer.py` | function verbatim; unit tests live in `stage3-results/tests/` |

## Deliberately not copied

| Original | Reason |
|---|---|
| `_integration/scripts/cleanup/*` (10 scripts: audit, plan, delete, organise) | Delete or move files in the private workspace; historical and risky |
| `_integration/scripts/final_recordings_validation_v1.py`, `finish_recordings_organization_v2.py` | Workspace-organisation housekeeping |
| `_integration/scripts/preparation/build_voice_master_manifest.py` (v1) | Superseded by v2 |
| three 5-line compatibility entry points in the dataset folders | Only forward to the copied scripts |
| `_integration/reports/workspace_migration/**` copies of scripts | Rollback receipts of the migration |
| `SCRIPT_INDEX.md`, `WORKSPACE_STATUS.md`, workspace `README.md` | Stale (written 16 Nov, M0 listed as "not yet trained"); replaced by this map and the READMEs |
