# External sources (pretrained models and external code)

Weights are never committed; they are downloaded once into the user's Hugging Face cache (outside the repository) by `run_experiment.py fetch-checkpoint`.

| Name | Used by | Source | Version / commit | License |
|---|---|---|---|---|
| wav2vec 2.0 Base, pretrained only (`facebook/wav2vec2-base`) | M2, M3 (frozen feature extractor) | https://huggingface.co/facebook/wav2vec2-base | revision `0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8`; files `config.json`, `preprocessor_config.json`, `pytorch_model.bin` (SHA-256 in `src/features.py`) | Apache-2.0 (model card metadata) |
| WavLM Base+ (`microsoft/wavlm-base-plus`) | M4 (frozen feature extractor) | https://huggingface.co/microsoft/wavlm-base-plus | revision `4c66d4806a428f2e922ccfa1a962776e232d487b`; files `config.json`, `preprocessor_config.json`, `pytorch_model.bin` (SHA-256 in `src/features.py`) | **Not stated in the model card metadata** (no `license` field). The card's License section links to https://github.com/microsoft/UniSpeech/blob/main/LICENSE (Creative Commons Attribution-ShareAlike 3.0 Unported). The card names https://github.com/microsoft/unilm/tree/master/wavlm as the original model, whose README refers to the root license of that repository, https://github.com/microsoft/unilm/blob/master/LICENSE (MIT). The two sources differ; see the note below |

Paper: A. Baevski, H. Zhou, A. Mohamed, M. Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", 2020, arXiv:2006.11477 (research card: `literature/04-wav2vec2/`).

Paper: S. Chen et al., "WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing", 2022, arXiv:2110.13900 (research card: `literature/05-wavlm/`).

**Licence note (WavLM Base+).** Checked on 2026-12-21 at the pinned revision: the Hugging Face model card has no `license` metadata field; its License section points to the UniSpeech repository's LICENSE (CC BY-SA 3.0), while the original WavLM code and checkpoints are published in the microsoft/unilm repository under MIT. Which of the two governs the checkpoint is not resolved here. The project uses the weights unmodified for research, never redistributes them and attributes the source above.
