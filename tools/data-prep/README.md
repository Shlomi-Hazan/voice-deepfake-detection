# Data-preparation and audit scripts (provenance)

Copies of the scripts that built the master manifest, ran the EDA and produced/audited the frozen P0 split. They document how the data artifacts were produced; **they are not needed to reproduce M0** (see `REPRODUCING.md`).

- `--root` now defaults to the `DATA_DIR` environment variable (falling back to the current directory). The old `__file__` compatibility shim was removed.
- Scripts without `--write` are read-only. Scripts with `--write` create files inside `--root/_integration/...`: do not run them against the shared research data unless you intend to regenerate artifacts. Several pin the master manifest SHA-256 and refuse to run otherwise.
- Not runnable end to end: dataset-preparation scripts that needed the original archives (deleted) are intentionally not included.
- `eda_voice_listen_spectrogram_v1.py` plays audio with macOS `afplay`.
- `prepare_stage1_m0_split_v1.py` and `plan_voice_protocol_splits_v1.py` handle the Internal Test role assignments; do not run them. The split is frozen.
