# External sources (pretrained models and external code)

Weights are never committed; they are downloaded once into the user's Hugging Face cache (outside the repository) by `run_experiment.py fetch-checkpoint`.

| Name | Used by | Source | Version / commit | License |
|---|---|---|---|---|
| wav2vec 2.0 Base, pretrained only (`facebook/wav2vec2-base`) | M2, M3 (frozen feature extractor) | https://huggingface.co/facebook/wav2vec2-base | revision `0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8`; files `config.json`, `preprocessor_config.json`, `pytorch_model.bin` (SHA-256 in `src/features.py`) | Apache-2.0 (model card metadata) |
| WavLM Base+ (`microsoft/wavlm-base-plus`) | M4 (frozen feature extractor) | https://huggingface.co/microsoft/wavlm-base-plus | revision `4c66d4806a428f2e922ccfa1a962776e232d487b`; files `config.json`, `preprocessor_config.json`, `pytorch_model.bin` (SHA-256 in `src/features.py`) | **Unresolved.** No `license` field in the model card metadata; two upstream sources name different licences (see the licence note below) |

Paper: A. Baevski, H. Zhou, A. Mohamed, M. Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", 2020, arXiv:2006.11477 (research card: `literature/04-wav2vec2/`).

Paper: S. Chen et al., "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing", 2022, arXiv:2110.13900 (research card: `literature/05-wavlm/`).

**Licence note (WavLM Base+).** Checked on 2026-12-21: the model card at the pinned revision, and the two GitHub repositories on their default branches.

- **Hugging Face model card** (`README.md` at the pinned revision): the card's metadata has no `license` field. The card's "License" section says that the official license can be found at https://github.com/microsoft/UniSpeech/blob/main/LICENSE.
- **That file** (microsoft/UniSpeech, branch `main`) is the text of the Creative Commons "Attribution-ShareAlike 3.0 Unported" licence.
- **The original model:** the card names https://github.com/microsoft/unilm/tree/master/wavlm as the original model. The README in that folder says the project is licensed under the LICENSE file in the repository root. That file, https://github.com/microsoft/unilm/blob/master/LICENSE, is "The MIT License (MIT)".
- **Status:** the sources name different licences, and which one applies to this checkpoint is unresolved. This note draws no legal conclusion either way.
- **Our use:** the frozen weights are used for inference only (feature extraction). They are downloaded into the user's local Hugging Face cache outside the repository, never committed to this repository and never redistributed.
