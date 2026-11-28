# Stage 2 - Experiment design (week 7, 15%)
Deliverables: 2-page design document + short feedback meeting.

## Code that already exists for Stage 2 planning

Read-only diagnostics that probe which evaluation protocols the data can support (P1 leave-one-generator-out, P2 cross-dataset). They are **planning tools, not an approved protocol**: no Stage 2 protocol has been chosen or locked, and none of these scripts was used to select a model.

- [`tools/data-prep/validation/README.md`](../tools/data-prep/validation/README.md): status, inputs, outputs and safety rules of every audit/planning script (`audit_voice_protocol_candidates_v1.py`, `audit_voice_protocol_feasibility_v2.py`, `compare_p1_source_vs_speaker_v1.py`, ...).
- Findings so far (descriptive, on counts alone): [`stage1-review/eda/supporting/voice_eda_stage1_synthesis_v1.md`](../stage1-review/eda/supporting/voice_eda_stage1_synthesis_v1.md) section 6, and [`stage1-review/eda/tables/split_feasibility_by_generator_v1.csv`](../stage1-review/eda/tables/split_feasibility_by_generator_v1.csv).
- The frozen Stage 1 baseline split and its limits: [`stage1-review/split-protocol/CURRENT_SPLIT_STATUS.md`](../stage1-review/split-protocol/CURRENT_SPLIT_STATUS.md).
