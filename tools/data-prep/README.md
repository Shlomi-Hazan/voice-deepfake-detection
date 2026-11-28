# Data-preparation, audit and planning scripts

Copies of the scripts that prepared the data, built the master manifest, ran the EDA, audited the splits and probed Stage 2 protocols. They document **how the research artefacts were produced**; they are **not needed to reproduce M0** (see [`../../REPRODUCING.md`](../../REPRODUCING.md)).

> Being in Git does not mean a script's protocol is approved or that the experiment was run. Each folder's README states the status of every script.

| Folder | Contents | Status | README |
|---|---|---|---|
| [`dataset-prep/`](dataset-prep/) | How the 4-second clips of ASVspoof 5, CodecFake, M-AILABS, MLAAD-tiny and PhonemeDF were selected, extracted, checked and cropped (17 scripts) | Historical, **reference only**; not re-runnable from scratch (source archives deleted) | [`dataset-prep/README.md`](dataset-prep/README.md) |
| [`manifest/`](manifest/) | `build_voice_master_manifest_v2.py`: builds the 3,310-row master manifest (SHA-256 `314079ba...c589cb`) | Executed (Stage 1); `--write` creates the manifest | this file |
| [`eda/`](eda/) | Four EDA scripts: metadata, acoustic, confounding, listening/spectrograms | Executed (Stage 1); produced `stage1-review/eda/tables/` | this file |
| [`validation/`](validation/) | Provenance and split-feasibility audits, the two frozen split scripts, and the **Stage 2 planning** scripts | Mixed: *Executed*, *Planning*, *Frozen: do not run*, *Historical* | [`validation/README.md`](validation/README.md) |

Map from the original private-workspace locations to this repository: [`SCRIPT_MAP.md`](SCRIPT_MAP.md). Complete script inventory and decisions: [`SCRIPT_COVERAGE.md`](SCRIPT_COVERAGE.md). How the data was produced, what was deleted, and which steps are reproducible: [`PROVENANCE_SUMMARY.md`](PROVENANCE_SUMMARY.md).

## Common conventions and rules

- `--root` defaults to the `DATA_DIR` environment variable (falling back to the current directory); the old `__file__` compatibility shim was removed from the Stage 1 copies. The `dataset-prep/` scripts are verbatim originals and are started from inside the dataset folder.
- Scripts without `--write`/`--extract`/`--save` are read-only. Scripts with those flags create files inside the private data folder: **do not run them against the shared research data** unless you intend to regenerate artefacts. Several pin the master manifest SHA-256 and refuse to run otherwise.
- `prepare_stage1_m0_split_v1.py` and `plan_voice_protocol_splits_v1.py` handle Internal Test role assignments; **do not run them**. The P0 split is frozen.
- `eda_voice_listen_spectrogram_v1.py` plays audio with macOS `afplay`.
- No script here trains a model. None reads the Internal Test split for evaluation.
- Dependencies: standard library for manifest/validation/most EDA; `numpy`, `soundfile` for cropping/QA; `numpy`, `matplotlib` for the spectrogram script. See `environment.yml`.
