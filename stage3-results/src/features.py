"""Feature extraction interface and local feature cache.

Extractors are small objects with a name, a JSON-able config and ``extract(path)``. The cache
(``<OUTPUT_DIR>/feature_cache``, git-ignored, never committed) is keyed by the clip's
``audio_sha256`` (already verified by ``check_data.py``) and a hash of the extractor
name + config, so a changed extractor can never read stale features.

Only development-pool clips are ever extracted (``build_matrix`` takes the allowlisted pool).
"""
from __future__ import annotations

import hashlib
import json
import os
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class FeatureExtractor(ABC):
    name: str = "base"

    @abstractmethod
    def config(self) -> dict:
        """JSON-able description of everything that determines the output."""

    @abstractmethod
    def extract(self, audio_path) -> np.ndarray:
        """Return a 1-D finite float vector for one clip."""

    def key(self) -> str:
        blob = json.dumps({"name": self.name, "config": self.config()}, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


class MFCCMeanStd(FeatureExtractor):
    """M0 representation: 20 MFCC, mean and std over time (40-d). Identical to the Stage 1 notebook."""
    name = "mfcc_mean_std"

    def __init__(self, sr=16000, n_mfcc=20, n_fft=400, hop_length=160):
        self.sr, self.n_mfcc, self.n_fft, self.hop_length = sr, n_mfcc, n_fft, hop_length

    def config(self):
        return {"sr_hz": self.sr, "n_mfcc": self.n_mfcc, "n_fft": self.n_fft, "hop_length": self.hop_length,
                "aggregation": "20 MFCC means + 20 MFCC standard deviations", "feature_dtype": "float32"}

    def extract(self, audio_path):
        import librosa                                   # imported lazily: only the extractor needs it
        audio, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=self.n_mfcc, n_fft=self.n_fft, hop_length=self.hop_length)
        return np.concatenate([np.mean(mfcc, axis=1), np.std(mfcc, axis=1)])


class FeatureCache:
    """One .npz per extractor key: parallel arrays ``sha`` (audio_sha256) and ``X``."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def _path(self, extractor):
        return self.folder / f"{extractor.name}_{extractor.key()}.npz"

    def load(self, extractor) -> dict:
        path = self._path(extractor)
        if not path.is_file():
            return {}
        with np.load(path, allow_pickle=False) as data:
            return dict(zip(data["sha"].tolist(), data["X"]))

    def save(self, extractor, table: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(extractor)
        tmp = path.with_suffix(".tmp.npz")
        shas = sorted(table)
        np.savez_compressed(tmp, sha=np.array(shas, dtype=str), X=np.vstack([table[s] for s in shas]))
        os.replace(tmp, path)


def matrix_sha256(X: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(X, dtype=np.float32).tobytes()).hexdigest()


def build_matrix(pool, extractor: FeatureExtractor, data_dir, cache_dir=None) -> np.ndarray:
    """Feature matrix aligned with the rows of ``pool`` (float32). Missing audio is an error."""
    cache = FeatureCache(cache_dir) if cache_dir else None
    table = cache.load(extractor) if cache else {}
    new = 0
    for sha, rel in zip(pool["audio_sha256"], pool["audio_path"]):
        if sha in table:
            continue
        path = Path(data_dir) / rel
        if not path.is_file():
            raise FileNotFoundError(f"Recording is missing: {rel}")
        vec = np.asarray(extractor.extract(path), dtype=np.float32)
        if vec.ndim != 1 or not np.isfinite(vec).all():
            raise ValueError("extractor returned a non-1D or non-finite vector")
        table[sha] = vec
        new += 1
    if cache and new:
        cache.save(extractor, table)
    X = np.vstack([table[s] for s in pool["audio_sha256"]]).astype(np.float32)
    return X
