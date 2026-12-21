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
import platform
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


W2V2_MODEL_ID = "facebook/wav2vec2-base"                 # pretrained only, NOT the ASR-fine-tuned -960h
W2V2_REVISION = "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"  # Hugging Face commit of the model repo (main)
# SHA-256 of the files read from that revision; verified at load time, so a changed file cannot pass.
W2V2_FILE_SHA256 = {
    "config.json": "4937977e24d12d1bba70cdce8709c3c04807a8e4ae8ddac4229c48c436ae99ae",
    "preprocessor_config.json": "b225d617c025463b9e157e06afea8b90dc7078fc70b013c533328423e0486b4a",
    "pytorch_model.bin": "3249fe98bfc62fcbc26067f724716a6ec49d12c4728a2af1df659013905dff21",
}
# Model-config overrides: no SpecAugment-style time/feature masking and no layerdrop at extraction.
W2V2_CONFIG_OVERRIDES = {"apply_spec_augment": False, "mask_time_prob": 0.0, "mask_feature_prob": 0.0, "layerdrop": 0.0}


def pool_layer_average_mean_std(hidden_states, layers) -> np.ndarray:
    """Fixed M2 pooling on one clip's hidden states (each array: frames x dim).

    1. equal-weight elementwise average of ``hidden_states[l]`` for ``l in layers`` (one
       frames x dim matrix); ``hidden_states[0]`` (the projected CNN features before the first
       Transformer layer) is excluded by the caller's ``layers`` = 1..12;
    2. mean and population standard deviation (ddof = 0) over frames OF THAT AVERAGE;
    3. concatenation [mean, std] as float32 (2 * dim values).
    The std of the average is not the average of the per-layer stds; this order is the definition.
    """
    stack = np.stack([np.asarray(hidden_states[l], dtype=np.float64) for l in layers])  # L x T x D
    avg = stack.mean(axis=0)                                                            # T x D
    return np.concatenate([avg.mean(axis=0), avg.std(axis=0, ddof=0)]).astype(np.float32)


class Wav2Vec2LayerAvgMeanStd(FeatureExtractor):
    """M2 (and M3) representation: frozen wav2vec 2.0 Base, average of Transformer layers 1-12,
    mean + std over time (1,536-d float32). Contract section 8; parameters in section 12.

    Pipeline per clip (no VAD, trimming, augmentation or loudness normalisation):
      1. ``librosa.load(sr=16000, mono=True)``; the clip must be exactly 64,000 samples (an error
         otherwise: nothing is padded or truncated);
      2. the checkpoint's ``Wav2Vec2FeatureExtractor`` (do_normalize=True: per-clip zero mean,
         unit variance; no padding; no attention mask: the checkpoint has return_attention_mask
         false and feat_extract_norm "group", for which Hugging Face documents that the model
         is called without an attention mask);
      3. ``Wav2Vec2Model`` loaded from the pinned revision, ``eval()``, every parameter
         ``requires_grad=False``, run under ``torch.inference_mode()`` in float32, with
         SpecAugment masking and layerdrop switched off in the config (``W2V2_CONFIG_OVERRIDES``);
         the pretraining heads (quantizer, project_q/project_hid) are not loaded and not used;
      4. ``output_hidden_states=True``: 13 tensors; ``hidden_states[0]`` is excluded and
         ``hidden_states[1:13]`` (Transformer layers 1-12) are averaged with equal weights;
      5. mean and std (ddof = 0) over the 199 frames of that average -> 768 + 768 values.
    No Fake label, score or detection result is used anywhere in extraction.

    Device policy: CPU float32 (the reference). ``device`` is part of the config and therefore
    of the cache key, so CPU and MPS features can never share a cache entry. The torch thread
    count and the batch size (1 clip per forward pass) are fixed and recorded. The model is
    loaded once per extractor instance, only from the local Hugging Face cache
    (``local_files_only=True``); ``download()`` fetches the pinned files once.
    """
    name = "wav2vec2_base_l1-12avg_mean_std"
    IMPLEMENTATION_VERSION = 1

    def __init__(self, device="cpu", num_threads=4, layers=tuple(range(1, 13)), model_id=W2V2_MODEL_ID,
                 revision=W2V2_REVISION, file_sha256=None, sr=16000, n_samples=64000):
        self.device, self.num_threads, self.layers = device, int(num_threads), tuple(int(l) for l in layers)
        self.model_id, self.revision = model_id, revision
        self.file_sha256 = dict(file_sha256 or W2V2_FILE_SHA256)
        self.sr, self.n_samples, self.batch_size, self.dtype = sr, n_samples, 1, "float32"
        self._model = self._processor = None

    # ---------------------------------------------------------------- definition (no torch needed)
    def config(self):
        return {"model_id": self.model_id, "revision": self.revision, "files_sha256": self.file_sha256,
                "model_class": "transformers.Wav2Vec2Model", "config_overrides": W2V2_CONFIG_OVERRIDES,
                "processor": {"class": "transformers.Wav2Vec2FeatureExtractor", "do_normalize": True,
                              "sampling_rate": self.sr, "padding": False, "attention_mask": False},
                "audio": {"loader": "librosa.load(sr=16000, mono=True)", "samples": self.n_samples,
                          "pad_or_truncate": "never (error if the length differs)", "other_preprocessing": None},
                "hidden_states": {"count": 13, "excluded": [0], "layers": list(self.layers),
                                  "layer_combination": "equal-weight elementwise mean"},
                "pooling": "mean and std (ddof=0) over frames of the layer average, concatenated [mean, std]",
                "dim": 1536, "feature_dtype": "float32", "inference_dtype": self.dtype, "device": self.device,
                "platform": f"{platform.system()}-{platform.machine()}",
                "torch_num_threads": self.num_threads, "batch_size": self.batch_size,
                "deterministic_algorithms": True, "implementation_version": self.IMPLEMENTATION_VERSION,
                "versions": self._versions()}

    @staticmethod
    def _versions():
        import importlib.metadata as md
        out = {}
        for pkg in ("torch", "transformers", "huggingface_hub", "librosa", "soxr", "soundfile", "numpy"):
            try:
                out[pkg] = md.version(pkg)
            except md.PackageNotFoundError:
                out[pkg] = None
        return out

    # ---------------------------------------------------------------- loading
    def _local_file(self, filename):
        from huggingface_hub import hf_hub_download
        return hf_hub_download(self.model_id, filename, revision=self.revision, local_files_only=True)

    def download(self):
        """One-time download of exactly the pinned files into the user's Hugging Face cache."""
        from huggingface_hub import hf_hub_download
        for filename in self.file_sha256:
            hf_hub_download(self.model_id, filename, revision=self.revision)
        self._verify_files()

    def _verify_files(self):
        for filename, expected in self.file_sha256.items():
            h = hashlib.sha256()
            with open(self._local_file(filename), "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
            if h.hexdigest() != expected:
                raise ValueError(f"{self.model_id}@{self.revision}: {filename} does not match its pinned SHA-256")

    def load(self):
        """Load processor and frozen model once; later calls reuse them."""
        if self._model is not None:
            return self._model, self._processor
        import torch
        from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model
        self._verify_files()
        torch.set_num_threads(self.num_threads)
        torch.use_deterministic_algorithms(True)
        kw = dict(revision=self.revision, local_files_only=True)
        processor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_id, **kw)
        if not (processor.do_normalize and processor.sampling_rate == self.sr and not processor.return_attention_mask):
            raise ValueError("unexpected processor configuration for the pinned checkpoint")
        cfg = Wav2Vec2Config.from_pretrained(self.model_id, **kw, **W2V2_CONFIG_OVERRIDES)
        model, info = Wav2Vec2Model.from_pretrained(self.model_id, config=cfg, output_loading_info=True,
                                                    dtype=torch.float32, **kw)
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise ValueError(f"checkpoint did not load completely: {info}")
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model = model.to(self.device)
        actual = {p.device.type for p in model.parameters()} | {p.dtype for p in model.parameters()}
        if actual != {torch.device(self.device).type, torch.float32}:
            raise RuntimeError(f"model is not entirely on {self.device} in float32: {actual}")
        self._model, self._processor = model, processor
        return self._model, self._processor

    # ---------------------------------------------------------------- extraction
    def hidden_states(self, audio_batch) -> list:
        """All 13 hidden states (numpy, batch x frames x 768) for equal-length 1-D float signals."""
        import torch
        model, processor = self.load()
        for a in audio_batch:
            if np.asarray(a).ndim != 1 or len(a) != self.n_samples:
                raise ValueError(f"expected 1-D clips of exactly {self.n_samples} samples")
        inputs = processor([np.asarray(a, dtype=np.float32) for a in audio_batch], sampling_rate=self.sr,
                           return_tensors="pt", padding=False, return_attention_mask=False)
        with torch.inference_mode():
            out = model(inputs["input_values"].to(device=self.device, dtype=torch.float32), output_hidden_states=True)
        if len(out.hidden_states) != 13:
            raise ValueError(f"expected 13 hidden states, got {len(out.hidden_states)}")
        return [h.detach().to("cpu", torch.float32).numpy() for h in out.hidden_states]

    def embed(self, audio_batch) -> np.ndarray:
        """Pooled 1,536-d embeddings (batch x 1536) for equal-length clips."""
        hs = self.hidden_states(audio_batch)
        return np.stack([pool_layer_average_mean_std([h[i] for h in hs], self.layers) for i in range(len(audio_batch))])

    def extract(self, audio_path):
        import librosa
        audio, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        if sr != self.sr or len(audio) != self.n_samples:
            raise ValueError(f"clip is not {self.n_samples} samples at {self.sr} Hz; nothing is padded or truncated")
        return self.embed([audio])[0]                    # batch size 1


WAVLM_MODEL_ID = "microsoft/wavlm-base-plus"
WAVLM_REVISION = "4c66d4806a428f2e922ccfa1a962776e232d487b"   # Hugging Face commit of the model repo (main)
WAVLM_FILE_SHA256 = {
    "config.json": "fea6df1c2700a3954fc07e70588aecc9055eeb28db2ff57151a2db0d19180ed4",
    "preprocessor_config.json": "99272fe8ccfab114b68b478681ea47ee3a1ce62bb788cb92dd6e4f69fb1f1da2",
    "pytorch_model.bin": "3bb273a6ace99408b50cfc81afdbb7ef2de02da2eab0234e18db608ce692fe51",
}
# Same overrides as M2. The pinned config has apply_spec_augment=True, mask_time_prob=0.05, layerdrop=0.05.
WAVLM_CONFIG_OVERRIDES = {"apply_spec_augment": False, "mask_time_prob": 0.0, "mask_feature_prob": 0.0, "layerdrop": 0.0}
# Feature-extractor settings READ from the pinned preprocessor_config.json (they differ from wav2vec 2.0 Base):
# no per-clip normalisation, and the processor would return an attention mask by default.
WAVLM_PROCESSOR = {"class": "transformers.Wav2Vec2FeatureExtractor", "do_normalize": False,
                   "return_attention_mask_default": True, "sampling_rate": 16000, "feature_size": 1,
                   "padding_value": 0.0}
# Model-config fields that define the architecture (read from the pinned config.json; max_bucket_distance is
# absent there and takes the transformers WavLMConfig default).
WAVLM_ARCHITECTURE = {"num_hidden_layers": 12, "hidden_size": 768, "feat_extract_norm": "group",
                      "do_stable_layer_norm": False, "num_buckets": 320, "max_bucket_distance": 800}


class WavLMLayerAvgMeanStd(Wav2Vec2LayerAvgMeanStd):
    """M4 representation: the M2 pipeline with only the backbone replaced by frozen WavLM Base+.

    Contract section 8 ("same fixed rule as M2"); parameters in section 12. Shared with M2 unchanged:
    audio loading (64,000 samples, nothing padded or truncated), batch size 1, CPU float32, 4 threads,
    deterministic algorithms, ``hidden_states[1:13]`` averaged with equal weights and
    ``pool_layer_average_mean_std`` (mean + std, ddof = 0, 1,536-d float32). Different, as read from
    the pinned checkpoint:
      * processor: ``do_normalize=False``, so the samples are passed through unchanged (no per-clip
        normalisation is added); no attention mask is passed. The processor's default would return an
        all-ones mask for an unpadded clip; on synthetic audio the hidden states with and without it
        are identical (max difference 0.0) at batch size 1;
      * model: ``WavLMModel`` (gated relative position bias), with the same masking/layerdrop overrides.
    The M2 class is not modified; this subclass only overrides the model identity, ``config`` and
    ``load``.
    """
    name = "wavlm_base_plus_l1-12avg_mean_std"
    IMPLEMENTATION_VERSION = 1

    def __init__(self, device="cpu", num_threads=4, layers=tuple(range(1, 13)), model_id=WAVLM_MODEL_ID,
                 revision=WAVLM_REVISION, file_sha256=None, sr=16000, n_samples=64000):
        super().__init__(device=device, num_threads=num_threads, layers=layers, model_id=model_id, revision=revision,
                         file_sha256=dict(file_sha256 or WAVLM_FILE_SHA256), sr=sr, n_samples=n_samples)

    def config(self):
        c = super().config()
        c.update({"model_class": "transformers.WavLMModel", "config_overrides": WAVLM_CONFIG_OVERRIDES,
                  "processor": {**WAVLM_PROCESSOR, "padding": False, "attention_mask": False,
                                "additional_normalisation": None},
                  "architecture": WAVLM_ARCHITECTURE})
        return c

    def load(self):
        """Load processor and frozen WavLM once; later calls reuse them."""
        if self._model is not None:
            return self._model, self._processor
        import torch
        from transformers import Wav2Vec2FeatureExtractor, WavLMConfig, WavLMModel
        self._verify_files()
        torch.set_num_threads(self.num_threads)
        torch.use_deterministic_algorithms(True)
        kw = dict(revision=self.revision, local_files_only=True)
        processor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_id, **kw)
        read = {"do_normalize": processor.do_normalize, "return_attention_mask_default": processor.return_attention_mask,
                "sampling_rate": processor.sampling_rate, "feature_size": processor.feature_size,
                "padding_value": processor.padding_value}
        if read != {k: v for k, v in WAVLM_PROCESSOR.items() if k != "class"}:
            raise ValueError(f"unexpected processor configuration for the pinned checkpoint: {read}")
        cfg = WavLMConfig.from_pretrained(self.model_id, **kw, **WAVLM_CONFIG_OVERRIDES)
        if {k: getattr(cfg, k) for k in WAVLM_ARCHITECTURE} != WAVLM_ARCHITECTURE:
            raise ValueError("unexpected model configuration for the pinned checkpoint")
        model, info = WavLMModel.from_pretrained(self.model_id, config=cfg, output_loading_info=True,
                                                 dtype=torch.float32, **kw)
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise ValueError(f"checkpoint did not load completely: {info}")
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        model = model.to(self.device)
        actual = {p.device.type for p in model.parameters()} | {p.dtype for p in model.parameters()}
        if actual != {torch.device(self.device).type, torch.float32}:
            raise RuntimeError(f"model is not entirely on {self.device} in float32: {actual}")
        self._model, self._processor = model, processor
        return self._model, self._processor


EXTRACTORS = {MFCCMeanStd.name: MFCCMeanStd, CQCCMeanStd.name: CQCCMeanStd,
              Wav2Vec2LayerAvgMeanStd.name: Wav2Vec2LayerAvgMeanStd,
              WavLMLayerAvgMeanStd.name: WavLMLayerAvgMeanStd}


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


class FeatureCacheIncomplete(RuntimeError):
    """``require_cached=True`` and the cache entry of this extractor key is missing, incomplete or inconsistent."""


def build_matrix(pool, extractor: FeatureExtractor, data_dir, cache_dir=None, *, require_cached: bool = False,
                 stats: dict | None = None) -> np.ndarray:
    """Feature matrix aligned with the rows of ``pool`` (float32). Missing audio is an error.

    ``require_cached=True`` (M3, which reuses the M2 representation): every clip must already be in the
    cache entry of this extractor key, with one finite 1-D vector of a single dimension; otherwise
    ``FeatureCacheIncomplete`` is raised and nothing is extracted. ``stats`` (optional) receives the
    number of clips extracted and served from the cache.
    """
    cache = FeatureCache(cache_dir) if cache_dir else None
    table = cache.load(extractor) if cache else {}
    if require_cached:
        where = f"{extractor.name}_{extractor.key()}"
        missing = sum(sha not in table for sha in pool["audio_sha256"])
        if not cache or missing:
            raise FeatureCacheIncomplete(f"feature cache {where}: {missing if cache else len(pool)} of {len(pool)} clips "
                                         "missing; populate it with the M2 extraction (stage3 --model M2) first")
        vecs = [np.asarray(table[sha]) for sha in pool["audio_sha256"]]
        if len({v.shape for v in vecs}) != 1 or vecs[0].ndim != 1 or not all(np.isfinite(v).all() for v in vecs):
            raise FeatureCacheIncomplete(f"feature cache {where}: inconsistent or non-finite vectors")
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
    if stats is not None:
        stats.update({"extracted": new, "from_cache": int(len(pool) - new)})
    X = np.vstack([table[s] for s in pool["audio_sha256"]]).astype(np.float32)
    return X
