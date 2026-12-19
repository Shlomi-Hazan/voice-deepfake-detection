# Stage 2 - Experiment design (week 7, 15%)
Deliverables: 2-page design document + short feedback meeting.

**Status: `PRIMARY_PROTOCOL_LOCKED`** (Evaluation Contract v1.0, 19 December 2026). The contract was committed before any model other than M0 was trained or scored; later changes go in its section 12 (deviations log).

## Deliverables and governing documents

| File | What it is |
|---|---|
| [`stage2-experimental-design.en.pdf`](stage2-experimental-design.en.pdf) / [`.md`](stage2-experimental-design.en.md) | The 2-page Stage 2 design document: research question, hypotheses, approaches, evaluation protocol, risks |
| [`evaluation-contract.en.md`](evaluation-contract.en.md) | Evaluation Contract v1.0: data pools, P0-CV / P1a / P1b / P2, metrics and thresholds, Internal Test governance, models, decision rule, pinned fold-assignment hashes |
| [`feasibility/`](feasibility/) | Aggregate counts from the read-only feasibility audit that the contract rests on |
| [`research-synthesis-blueprint.en.md`](research-synthesis-blueprint.en.md) ([HE](research-synthesis-blueprint.he.md)) | Document B v2.5: the research blueprint. Applies where the contract is silent |
| [`appendix-c-m0-error-analysis.en.md`](appendix-c-m0-error-analysis.en.md) | Appendix C: post-M0 error-analysis metrics (PH1-PH4 are post-hoc) |

## Code that supports the Stage 2 protocol

Read-only diagnostics that probed which evaluation protocols the data can support (P1 leave-one-generator-out, P2 cross-dataset). They are planning tools: none was used to select a model. The protocol they informed is the one locked in the contract above; the decisive audit is [`audit_stage2_protocol_feasibility_v1.py`](../tools/data-prep/validation/audit_stage2_protocol_feasibility_v1.py), whose aggregate output is in [`feasibility/`](feasibility/).

- [`tools/data-prep/validation/README.md`](../tools/data-prep/validation/README.md): status, inputs, outputs and safety rules of every audit/planning script (`audit_voice_protocol_candidates_v1.py`, `audit_voice_protocol_feasibility_v2.py`, `compare_p1_source_vs_speaker_v1.py`, ...).
- Findings so far (descriptive, on counts alone): [`stage1-review/eda/supporting/voice_eda_stage1_synthesis_v1.md`](../stage1-review/eda/supporting/voice_eda_stage1_synthesis_v1.md) section 6, and [`stage1-review/eda/tables/split_feasibility_by_generator_v1.csv`](../stage1-review/eda/tables/split_feasibility_by_generator_v1.csv).
- The frozen Stage 1 baseline split and its limits: [`stage1-review/split-protocol/CURRENT_SPLIT_STATUS.md`](../stage1-review/split-protocol/CURRENT_SPLIT_STATUS.md).
