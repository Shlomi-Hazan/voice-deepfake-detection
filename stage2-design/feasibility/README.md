# Stage 2 protocol feasibility: aggregate summary

Output of the read-only audit [`tools/data-prep/validation/audit_stage2_protocol_feasibility_v1.py`](../../tools/data-prep/validation/audit_stage2_protocol_feasibility_v1.py), run on the 1,260-clip development pool (P0 Train + Validation). It is the evidence behind the protocol decisions in [`../evaluation-contract.en.md`](../evaluation-contract.en.md).

- [`stage2_feasibility_summary.md`](stage2_feasibility_summary.md): human-readable tables (grouping components, P0-CV folds, P1a/P1b counts, P2 counts, overlap checks, verdicts).
- [`stage2_feasibility_summary.json`](stage2_feasibility_summary.json): the same numbers in machine-readable form.

**Counts only.** The audit used no features, models, scores or EER. Neither file contains per-clip rows, clip ids, file paths or speaker ids. The only identifiers are the SHA-256 hashes of the three P0-CV fold-assignment files, which the contract pins.

**Kept local, never committed.** The per-clip fold assignments (`stage2_feasibility_P0CV_repeat{0,1,2}_seed*.csv`) are written to `OUTPUT_DIR` (`stage1-review/results/_local/` by default), which is git-ignored. They can be regenerated deterministically from the private data with the script (same seeds, same hashes).

The verdict thresholds inside the script are planning heuristics, not statistical tests. The Internal Test split file was not opened.
