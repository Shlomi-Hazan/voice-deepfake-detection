# Dataset-preparation scripts (provenance, reference only)

These are the original scripts that turned the five public datasets into the **4-second, 16 kHz, mono, 16-bit WAV clips** used in the project (3,310 clips in the master manifest). They are kept so that the way the processed data was created is documented.

> **Status: HISTORICAL / REFERENCE-ONLY. This is not a reproducible "from scratch" pipeline.**
> - The original dataset archives (ASVspoof 5 FLAC tars, CodecFake ZIPs, M-AILABS TGZ) were deleted after the samples were extracted; re-running the *selection and extraction* steps requires downloading the datasets again.
> - No preparation script was re-executed while building this repository. They are syntax-checked only.
> - The frozen, hash-pinned outputs (manifest, split files) are what the experiments depend on, not these scripts. See [`../../../REPRODUCING.md`](../../../REPRODUCING.md).
> - The scripts are verbatim copies of the originals (one exception, `repair_asvspoof5_short.py`, see below): they were **not** adapted to `DATA_DIR`. Most are meant to be started from inside the corresponding dataset folder of the private workspace (`Recordings/<Dataset>/`), with relative paths.

Licences of the datasets and citation duty: see [`../../../data/README.md`](../../../data/README.md).

## How a clip was created (common steps)

1. **Select** a reproducible (seeded, quota-based) sample from the dataset (steps `prepare_*`, `plan_*`).
2. **Extract** only the selected audio files.
3. **Quality-check** (decode every file, flag very short clips, silence, clipping): the `audit_*` scripts.
4. **Crop** each clip to a 4-second window at the centre (`convert_*_4s`, `crop_*_4s`). CodecFake Real/Fake pairs share the same window; the other datasets are cropped independently. Policies: [`../../../stage1-review/eda/tables/crop_policies_v1.csv`](../../../stage1-review/eda/tables/crop_policies_v1.csv).
5. **Integrate** into the master manifest: [`../manifest/build_voice_master_manifest_v2.py`](../manifest/build_voice_master_manifest_v2.py) (SHA-256 `314079ba...c589cb`).

## Scripts

"Needs" lists inputs that are not in this repository. "Re-runnable?" is a judgement from the code and from what the private workspace holds; none was re-run.

### ASVspoof 5 (`asvspoof5/`)

| Script | Purpose | Needs | Writes | Re-runnable? |
|---|---|---|---|---|
| [`prepare_asvspoof5_sample.py`](asvspoof5/prepare_asvspoof5_sample.py) | Plan a seeded sample of the Development set from the protocol archive and the three FLAC tars; `--extract` extracts only the selected FLACs | protocol archive + FLAC `.tar` files (**deleted**) | selection manifest + summary, selected FLACs | No (archives gone) |
| [`repair_asvspoof5_short.py`](asvspoof5/repair_asvspoof5_short.py) | Replace four Development samples that were too short, keeping a replacement log. Creates and removes its own temporary trial files only; never rewrites the original manifest or the tars. **Public copy modified: the four rejected-clip IDs that the original hard-coded (`BAD_IDS`) are read from a private JSON file named by `ASVSPOOF5_BAD_IDS_FILE`; the logic is unchanged (see below)** | the FLAC tars (**deleted**) + the sample folder | final manifest, replacement log | No |
| [`convert_asvspoof5_4s.py`](asvspoof5/convert_asvspoof5_4s.py) | Centre-crop the 600 FLACs to 4 s WAV (`--dry-run` first) | extracted sample FLACs, numpy, soundfile | cropped WAVs, crop manifest + summary | Possible from the private extracted sample |
| [`audit_asvspoof5_archives.py`](asvspoof5/audit_asvspoof5_archives.py) | Read-only integrity check of the archives (never extracts audio) | the archives (**deleted**) | nothing | No |

### CodecFake (`codecfake/`)

| Script | Purpose | Needs | Writes | Re-runnable? |
|---|---|---|---|---|
| [`prepare_codecfake_pairs.py`](codecfake/prepare_codecfake_pairs.py) | Select 300 matched Real/Fake pairs (100 each for `speech_tokenizer`, `dac`, `funcodec`) from the ZIPs with pre-extraction QA; `--extract` writes the selected WAVs | the CodecFake ZIPs (**deleted**), soundfile | pair manifest + summary, WAVs | No |
| [`convert_codecfake_pairs_4s.py`](codecfake/convert_codecfake_pairs_4s.py) | Crop each pair to a shared 4 s window anchored to the shorter waveform | extracted pairs, numpy, soundfile | cropped WAVs, crop manifest | Possible from the private extracted pairs |
| [`audit_codecfake_pairs.py`](codecfake/audit_codecfake_pairs.py) | Read-only full-waveform QA of the 300 pairs | extracted pairs | QA CSV/JSON under `codecfake_sample/qa/` | Possible |

### M-AILABS (`mailabs/`)

| Script | Purpose | Needs | Writes | Re-runnable? |
|---|---|---|---|---|
| [`prepare_mailabs_320.py`](mailabs/prepare_mailabs_320.py) | Select 320 Real utterances from the `en_UK`/`en_US` TGZ archives; `--extract` extracts only those. Contains a small path shim (lines 12-14) from the workspace migration | the M-AILABS TGZ files (**deleted**), soundfile | selection manifest + summary, WAVs | No |
| [`convert_mailabs_4s.py`](mailabs/convert_mailabs_4s.py) | Centre-crop to 4 s; refuses to overwrite | extracted WAVs, numpy, soundfile | cropped WAVs, crop manifest | Possible from the private extracted sample |
| [`audit_mailabs_320.py`](mailabs/audit_mailabs_320.py) | Read-only decode and 4 s window QA | extracted WAVs | QA CSV/JSON (never overwrites) | Possible |

### MLAAD-tiny (`mlaad-tiny/`)

| Script | Purpose | Needs | Writes | Re-runnable? |
|---|---|---|---|---|
| [`plan_mlaad_tiny_pairs.py`](mlaad-tiny/plan_mlaad_tiny_pairs.py) | Deterministic, read-only pairing plan (395 Real/Fake pairs); saves only with `--save-plan` | MLAAD-tiny `original/` and `fake/` folders | pair manifest (with `--save-plan`) | Needs the MLAAD-tiny download (kept locally) |
| [`audit_mlaad_tiny_pairs.py`](mlaad-tiny/audit_mlaad_tiny_pairs.py) | Full decode / signal QA of the 395 pairs | same | QA files under `mlaad_sample/qa/` | Possible |
| [`crop_mlaad_tiny_4s.py`](mlaad-tiny/crop_mlaad_tiny_4s.py) | Independent centre 4 s crops of the QA-approved pairs; dry run by default, `--write` creates new files only | same | cropped WAVs, crop manifest | Possible |

### PhonemeDF (`phonemedf/`)

| Script | Purpose | Needs | Writes | Re-runnable? |
|---|---|---|---|---|
| [`discover_dataset_manifests.py`](phonemedf/discover_dataset_manifests.py) | Read-only discovery of manifests and prepared WAV folders of the five datasets | the private workspace | nothing | Possible |
| [`crop_phonemedf_4s.py`](phonemedf/crop_phonemedf_4s.py) | Independent centre 4 s crops of the selected sample (1,000 clips); preflight by default, `--write` creates the crops and manifest | selected raw PhonemeDF files | cropped WAVs, crop manifest | Possible from the private raw sample |
| [`audit_phonemedf_audio.py`](phonemedf/audit_phonemedf_audio.py) | Full-decode, read-only-by-default QA (`--save` to store); nothing is discarded automatically | cropped sample | QA CSV/JSON with `--save` | Possible |
| [`review_phonemedf_flags.py`](phonemedf/review_phonemedf_flags.py) | Lists, and with `--play` plays (macOS `afplay`), a small review set of QA-flagged crops | cropped sample | nothing | Possible (macOS only for `--play`) |

**Private input of `repair_asvspoof5_short.py`.** The original script hard-coded four ASVspoof 5 `audio_id`s (the Development clips shorter than 4 s that were rejected and replaced; they are not in the master manifest). To avoid publishing recording identifiers, the public copy reads them from a JSON list (`["<audio_id>", ...]`, four entries) given by the environment variable `ASVSPOOF5_BAD_IDS_FILE`, and exits with an explanation if it is not set. The list is **not in this repository**; the authoritative original is `Recordings/ASVspoof5/Scripts/preparation/repair_asvspoof5_short.py`, and the replacement record is `asvspoof5_sample/replacement_log.csv` in the private data folder. The script also needs the deleted FLAC tars, so it cannot be re-run anyway.

**Gap:** no script that *selected* the PhonemeDF sample (1,000 clips) was found in the workspace; only the cropping, QA and discovery steps are documented here.

## Not copied (and why)

- Three 5-line "compatibility entry points" (`ASVspoof5/Scripts/prepare_asvspoof5_sample.py`, `CodecFake/prepare_codecfake_pairs.py`, `M-AILABS/prepare_mailabs_320.py`): they only forward to the scripts above.
- Older/duplicate versions of the manifest builder (v1) and the workspace-cleanup/migration scripts (`delete_*`, `organize_*`, ...): they delete or move files in the private workspace and have no value as documentation.

## Safety

- Several scripts write inside the dataset folders (`--extract`, `--write`, `--save`). **Do not run them against the shared research data** unless the intention is to regenerate artefacts; the frozen manifest and split hashes would no longer match.
- None of these scripts reads the Internal Test split, trains a model or touches model scores.
- Scripts that were written for the private workspace may print or write paths relative to it.

Back to [`../README.md`](../README.md).
