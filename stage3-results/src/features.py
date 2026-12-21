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


class CQCCMeanStd(FeatureExtractor):
    """M1 representation: CQCC, 20 static coefficients (C0..C19), mean and std over time (40-d).

    A Python CQCC implementation ADAPTED FROM Todisco, Delgado and Evans (2017), not an exact
    reproduction. Pipeline: variable-Q transform -> power -> log -> uniform resampling of the
    frequency axis -> DCT-II -> first 20 coefficients -> mean + std over frames.

    Parameters (contract section 12, 2026-12-19/20 rows):
      * fmax = 8 kHz, 9 octaves, fmin = 8000 / 2**9 = 15.625 Hz, B = 96 bins per octave
        (864 bins), hop 128 samples = 8 ms (501 frames per 4 s clip)          [literature]
      * ``librosa.vqt`` with ``filter_scale=1`` and ``gamma=None`` (librosa's own
        228.7 * alpha, about 1.651 Hz) [decision recorded in section 12]. The paper defines
        Q = 1/(2**(1/B) - 1) and N_k = fs * Q / f_k; librosa's Q at filter_scale=1 (1/alpha =
        138.5) matches it within 0.4 %, and with gamma = 0 the lowest window equals the paper's
        N_k (8.86 s). The paper adds gamma following Schoerkhuber et al. (2014),
        Gamma = 228.7 * (2**(1/B) - 2**(-1/B)), so bandwidths follow a constant fraction of
        the ERB; it gives no gamma-modified window formula. The same ERB rule is applied with
        the library's alpha (gamma = 228.7 * alpha_librosa), preserving the ERB-proportional
        form. gamma = 3.30 Hz (the paper's value inserted directly) is NOT used. Resulting
        windows: 9,070 / 3,806 / 271 samples for the lowest / middle / highest bin.
        ``filter_scale = 0.5`` was rejected (toolbox-internal convention, unverified; with it
        the top bin also exceeds Nyquist in librosa).
      * tuning = 0 (fixed frequency axis, no per-clip tuning estimate)          [own choice]
      * log power ln(|X|**2 + 1e-10)                                  [paper: log; eps own choice]
      * uniform resampling: d = 16 samples in the first octave, step fmin / d = 0.977 Hz, grid
        restricted to [lowest, highest CQT centre] (no extrapolation), cubic spline
        (not-a-knot) along frequency, vectorised over frames (8,118 grid points)
        [d and spline: read from the public preprint text, not verified against the PDF]
      * DCT-II, orthonormal; coefficients C0..C19 (the paper's "19 + C0")        [literature]
      * static coefficients only, no deltas (same as M0)                        [own choice]
      * mean + std (ddof = 0) over frames, float32; audio loaded at 16 kHz mono, no other
        preprocessing (same as M0)                                               [own choice]
    No parameter was chosen using detection performance; no course data was used to fix them.

    Differences from the paper / reference implementation: (1) transform implementation
    (librosa.vqt instead of the authors' MATLAB constant-Q toolbox); (2) gamma mapping onto
    librosa's bandwidth definition (above); (3) interpolation: cubic spline without the
    polyphase anti-aliasing filter the paper applies before resampling; (4) normalisation:
    librosa's filter normalisation (norm=1, scale=True) and eps 1e-10; (5) coefficient
    configuration: static 20 coefficients only, mean + std pooled for a linear classifier,
    instead of frame-level S/D/A features modelled by a GMM.
    """
    name = "cqcc_mean_std"

    def __init__(self, sr=16000, n_octaves=9, bins_per_octave=96, hop_length=128, n_coeff=20, d=16, eps=1e-10):
        self.sr, self.n_octaves, self.bpo, self.hop = sr, n_octaves, bins_per_octave, hop_length
        self.n_coeff, self.d, self.eps = n_coeff, d, eps
        self.fmin = (sr / 2) / 2 ** n_octaves
        self.n_bins = bins_per_octave * n_octaves
        self._grid = None

    def vqt_kwargs(self) -> dict:
        return dict(sr=self.sr, hop_length=self.hop, fmin=self.fmin, n_bins=self.n_bins, bins_per_octave=self.bpo,
                    intervals="equal", gamma=None, filter_scale=1, tuning=0.0, norm=1, sparsity=0.01, window="hann",
                    scale=True, pad_mode="constant", res_type="soxr_hq")

    def config(self):
        import librosa
        import scipy
        import soxr
        return {"sr_hz": self.sr, "transform": "librosa.vqt", "vqt": self.vqt_kwargs(), "fmax_hz": self.sr / 2,
                "n_octaves": self.n_octaves, "log": f"ln(|X|^2 + {self.eps})",
                "uniform_resampling": {"d": self.d, "step_hz": self.fmin / self.d, "range": "lowest..highest centre",
                                       "method": "scipy CubicSpline, not-a-knot, no extrapolation"},
                "dct": "type II, orthonormal", "coefficients": f"C0..C{self.n_coeff - 1}", "deltas": None,
                "aggregation": f"{self.n_coeff} CQCC means + {self.n_coeff} CQCC standard deviations (ddof=0)",
                "feature_dtype": "float32", "preprocessing": "librosa.load(sr=16000, mono=True) only",
                "librosa": librosa.__version__, "scipy": scipy.__version__,
                "soxr": soxr.__version__}

    def frequencies(self):
        import librosa
        return librosa.cqt_frequencies(self.n_bins, fmin=self.fmin, bins_per_octave=self.bpo)

    def uniform_grid(self):
        if self._grid is None:
            f = self.frequencies()
            step = self.fmin / self.d
            grid = f[0] + step * np.arange(int(np.floor((f[-1] - f[0]) / step)) + 1)
            assert grid[0] >= f[0] and grid[-1] <= f[-1]                     # never extrapolate
            self._grid = grid
        return self._grid

    def stages(self, audio) -> dict:
        """Every intermediate of the pipeline (used by ``coefficients`` and by the teaching notebook)."""
        import librosa
        from scipy.fft import dct
        from scipy.interpolate import CubicSpline
        C = librosa.vqt(np.asarray(audio, dtype=np.float32), **self.vqt_kwargs())
        log_power = np.log(np.abs(C).astype(np.float64) ** 2 + self.eps)
        uniform = CubicSpline(self.frequencies(), log_power, axis=0, bc_type="not-a-knot", extrapolate=False)(
            self.uniform_grid())
        cepstrum = dct(uniform, type=2, norm="ortho", axis=0)
        return {"vqt": C, "log_power": log_power, "uniform_log_power": uniform, "cqcc": cepstrum[: self.n_coeff]}

    def coefficients(self, audio) -> np.ndarray:
        """Frame-level CQCC (n_coeff x frames) for a 1-D signal at ``self.sr``."""
        return self.stages(audio)["cqcc"]

    def extract(self, audio_path):
        import librosa
        audio, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        cc = self.coefficients(audio)
        return np.concatenate([np.mean(cc, axis=1), np.std(cc, axis=1)])


EXTRACTORS = {MFCCMeanStd.name: MFCCMeanStd, CQCCMeanStd.name: CQCCMeanStd}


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
