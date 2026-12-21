# External sources (pretrained models and external code)

Weights are never committed; they are downloaded once into the user's Hugging Face cache (outside the repository) by `run_experiment.py fetch-checkpoint`.

| Name | Used by | Source | Version / commit | License |
|---|---|---|---|---|
| wav2vec 2.0 Base, pretrained only (`facebook/wav2vec2-base`) | M2, M3 (frozen feature extractor) | https://huggingface.co/facebook/wav2vec2-base | revision `0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8`; files `config.json`, `preprocessor_config.json`, `pytorch_model.bin` (SHA-256 in `src/features.py`) | Apache-2.0 (model card metadata) |

Paper: A. Baevski, H. Zhou, A. Mohamed, M. Auli, "wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations", 2020, arXiv:2006.11477 (research card: `literature/04-wav2vec2/`).
