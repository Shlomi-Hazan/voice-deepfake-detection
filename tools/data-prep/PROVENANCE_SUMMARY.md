# Data provenance and preparation summary

A readable account of how the processed data was produced, what was deleted along the way, and which steps of the research chain can be re-run. It condenses the private audit logs (`Recordings/_integration/reports/` and the per-dataset `*_sample/*summary*.json` files) so that the raw technical logs do not need to be published. Facts below were read from those files on 2026-11-28; no clip identifiers or personal paths are included.

Script-level coverage: [`SCRIPT_COVERAGE.md`](SCRIPT_COVERAGE.md). Script folders: [`dataset-prep/`](dataset-prep/README.md), [`validation/`](validation/README.md).

## 1. What was built

Five datasets were reduced to **3,310 clips of 4 s, 16 kHz, mono, 16-bit PCM** (1,515 Real / 1,795 Fake) listed in one master manifest, SHA-256 `314079bac7c1c4125711fe6d887fe728931bad98cb19ddcc402f876c3ac589cb`. The manifest records, per clip, the SHA-256 of the cropped audio and of the original source recording (`source_sha256`), so that re-acquired originals can be checked file by file.

## 2. Selection per dataset

All selections are seeded and deterministic (base seed `20261113`; the per-row seed is stored in each selection manifest).

| Dataset | Clips | Selection (from the private summaries) |
|---|---|---|
| ASVspoof 5 | 300 Real / 300 Fake | Development set; attacks A09-A16 (37-38 each); three codec conditions plus clean; 466 speakers. Four candidates shorter than 4 s were rejected and replaced with a separate seed (`base seed + 202`); the replacement log is kept privately |
| CodecFake | 300 Real / 300 Fake (300 pairs) | 100 pairs for each of `speech_tokenizer`, `dac`, `funcodec`; 97 speakers (1-10 pairs each); 782 candidates rejected as too short; maximum Real/Fake duration difference allowed 0.1 s; header checks first, full-waveform QA afterwards |
| M-AILABS | 320 Real | `en_UK` and `en_US` archives; four narrators x 80 utterances; 207 short candidates rejected |
| MLAAD-tiny | 395 Real / 395 Fake (395 pairs) | 79 language/generator groups (quotas of 5 or 10 clips); 6,107 eligible candidates; rejected: 1,558 short, 209 without a pair, 26 overlapping the course core (none selected) |
| PhonemeDF | 200 Real / 800 Fake | 200 source recordings x (1 Real + 4 systems: ChatterboxVC, MeloTTS, StarGANVC, XTTSv2); 23 speakers; heuristic QA flagged 70 sources, 15 priority samples were listened to and 3 centre crops with excessive silence were kept deliberately (fixed-centre policy, not re-cropped) |

Note: no script that performed the PhonemeDF *selection* was found; only its summary and the crop/QA scripts exist.

## 3. Audio processing

- Policy `center_4s_v1` (independent centre crop) for ASVspoof 5, M-AILABS, MLAAD-tiny and PhonemeDF; `paired_center_of_shorter_4s_v1` for CodecFake (both members of a pair share one window; maximum original pair duration difference 19.9 ms).
- No resampling, amplitude normalisation or denoising was applied to the ASVspoof 5 and CodecFake crops (stated in their crop summaries). Crop summaries record RMS ranges and near-full-scale fractions.
- Quality checks (full decode, flags for short/silent/clipped audio) were run per dataset; flags are dataset-specific heuristics, not speech detection.

## 4. Source archives and what happened to them

The original archives were large and were deleted on 2026-11-16 **without a backup** after the selected originals had been extracted and verified. The deletion logs record the SHA-256 and size of **only the eight archives listed below**; this is **not** a complete record of the source archives (see the gaps after the table):

| Archive (dataset) | Size (bytes) | SHA-256 |
|---|---:|---|
| `SpeechTokenizer.zip` (CodecFake) | 3,794,746,773 | `5afd905f373784141a3bb5e365d3bcacdc851030863ff03bbca8a432170c9647` |
| `descript-audio-codec-16khz.zip` (CodecFake) | 3,782,497,911 | `3b9dd5bb836d91c255a486e50028d67f248e14f4668f65e3562829da0efea9e6` |
| `funcodec-funcodec_en_libritts-16k-gr1nq32ds320.zip` (CodecFake) | 3,728,776,554 | `7119596655232e4f507b08ee013107dea4fb811e6f63bd3e9a8243636d800f5b` |
| `genuine.zip` (CodecFake) | 8,195,587,805 | `6cf78c8648062aed6d1a8e3619fd2fececa01075baf1ae864235ed937cc603b3` |
| `en_UK.tgz` (M-AILABS) | 3,720,763,355 | `32bf88455dbaf31ba11dceb90978b3500654a6057c28c744863a61493f8e9555` |
| `en_US.tgz` (M-AILABS) | 8,016,794,960 | `7c693148afc46d63181fd2e82ebc40ccc50e3610fa9810f8a4222f3b4ad2aa8c` |
| `ASVspoof5_protocols.tar.gz` | 20,669,392 | `ab4505dcce14306d99e60f4255dfdd0ee9988d225e7194698da219dda690ec81` (its eight protocol files were extracted and are kept privately) |
| `phonemedf_selected_raw_v1.zip` (a zip of the selected raw files; 1,002 members verified identical to the kept copies) | 394,887,525 | `198200596b520e4901dd670c8b319f2dff150992fb64cb22d01293ff5bb5f5e5` |

**Gaps (no hash, no record):** the three ASVspoof 5 FLAC archives (no deletion record was found; they are simply absent from the workspace), and the MLAAD-tiny download. For these, re-acquired originals can only be checked through the per-clip `source_sha256` values of the master manifest, not against an archive hash. Because three of the five datasets' archives have no recorded hash, original-audio provenance is **incomplete**.

## 5. Cleanup, migration and validation events (all 2026-11-16)

| Event | What it did | Safety evidence recorded |
|---|---|---|
| Six-archive deletion | Deleted the six CodecFake/M-AILABS archives above (31,239,167,358 bytes) | Before and after: master manifest SHA unchanged, all 3,310 audio paths present, extracted originals present (600 CodecFake, 320 M-AILABS); status `PASS_SIX_ARCHIVES_DELETED` |
| ASVspoof 5 protocol archive deletion | Removed a duplicate of the protocol archive after verifying its members against the extracted files | Pre/post receipts |
| PhonemeDF duplicate zip deletion | Removed the duplicate zip after verifying 1,002 members | Pre/post receipts |
| MLAAD-tiny cleanup | Deleted **14,500 unselected** audio files (7,505 `fake`, 6,995 `original`; 3,329,757,886 bytes) from a deletion plan restricted to exact regular audio files; the 790 selected sources and all non-audio files were protected | Plan hash recorded; 0 survivors; protected hashes verified after; per-file deletion journal kept privately |
| Workspace reorganisation | 26 file moves and text edits into the current folder layout; compatibility shims for three entry points | Migration receipts; master SHA unchanged |
| Final validation | 3,310 audio paths exist, 43 scripts parse, EER unit tests pass; `PASS` | Scope was limited: audio existence/size, script parsing, two regression tools. **No audio SHA re-verification and no end-to-end preprocessing re-run** |

The raw journals (including a multi-MB MLAAD plan listing individual file paths and hashes) stay in the private workspace; this summary is their research-relevant content.

## 6. Reproducibility chain

Each step is classified by the **evidence that exists**, not by what the code could in theory do:

- **A - Re-run and verified** (the check was actually executed and passed).
- **B - Re-runnable in principle from the prepared data** (code in Git and inputs present locally, but **not executed**; running it writes or regenerates files).
- **C - Requires re-downloading source data** (inputs no longer exist locally).
- **D - Incomplete: code, archive or hash is missing.**

Verification runs for category A were done on 2026-11-28: `check_data.py` (manifest, split CSVs and 1,260 Train/Validation clips against the contract hashes: all PASS; the Internal Test file was not opened) and `verify_m0.py` on the output of the authors' re-run of the official notebook the same day (`RESULT: M0 REPRODUCED`).

| # | Stage | Code in Git | Data needed | Data in `Recordings`? | Status |
|---|---|---|---|---|---|
| 1 | Original audio | Archive audit script (ASVspoof 5) | Dataset archives | **No** (deleted) | **C + D**: re-download needed; hashes exist for 8 archives only (section 4); none for the three ASVspoof 5 FLAC archives or the MLAAD-tiny download |
| 2 | Dataset selection | `prepare_*`, `plan_mlaad_tiny_pairs.py`, `repair_asvspoof5_short.py` | Archives; recorded seeds | Selection manifests and the selected originals: yes | **C + D**: regenerating the selection needs the archives; the PhonemeDF selection script is missing; the ASVspoof 5 repair needs a private ID list |
| 3 | 4-second crops | `convert_*_4s.py`, `crop_*_4s.py`, QA `audit_*` | Selected originals | Yes | **B** (not executed). Only the 1,260 Train/Validation clips were hash-verified; the other crops were checked for existence and size, not content hash, by the earlier workspace validation |
| 4 | Master manifest | `build_voice_master_manifest_v2.py` | Five per-dataset crop manifests | Yes | **A** for the manifest file's identity (SHA-256 equals the contract); **B** for rebuilding it with the builder (not executed) |
| 5 | EDA | `eda/*.py`; 16 tables in Git | Master manifest + 3,310 WAVs | Yes | **B** (not executed); the committed tables are results, not regenerated here |
| 6 | Frozen P0 split | `prepare_stage1_m0_split_v1.py`, `plan_voice_protocol_splits_v1.py` (**frozen: do not run**) | Master manifest, role-assignment and candidate files | Yes (private) | **A** for the split CSVs (contract hashes verified); regeneration is deliberately **not** done |
| 7 | Feature extraction | Official notebook | Train/Validation WAVs + CSVs | Yes | **A** (notebook re-run by the authors; metrics verified) |
| 8 | M0 training | Official notebook | Features | Yes | **A** |
| 9 | Validation metrics | Notebook, `eer.py`, `verify_m0.py`, reference JSON | Scores | Yes | **A** (`M0 REPRODUCED`) |

**Summary.** Stages 6 (as data), 7, 8 and 9 are verified from the private prepared data. Stages 3, 4 (rebuild) and 5 can in principle be re-run locally but were not. Stages 1 and 2 cannot be reproduced from scratch: they need re-downloaded datasets, and the record of the source archives is incomplete. **The pipeline as a whole is therefore not reproducible from scratch.**
