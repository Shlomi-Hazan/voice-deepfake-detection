"""Tests for the M4 representation (frozen WavLM Base+, the M2 pipeline with only the backbone replaced).

Groups, as for M2:
  * definition, pooling and cache tests: numpy only, run in every environment;
  * mocked tests: the network is replaced by a stub, so no weights are needed;
  * checkpoint integration tests on synthetic audio: they need torch, transformers and the pinned
    checkpoint in the local Hugging Face cache, and run only when W2V2_INTEGRATION=1 (no download:
    local_files_only=True).
"""
import importlib.metadata as md
import importlib.util
import os
import platform
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine  # noqa: E402
import features  # noqa: E402
import models  # noqa: E402
import splits  # noqa: E402
from dev_data import DevelopmentAllowlist, prepare_pool  # noqa: E402
from test_splits import synthetic_raw  # noqa: E402

HAS_TORCH = all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers", "huggingface_hub"))
HAS_LIBROSA = importlib.util.find_spec("librosa") is not None and importlib.util.find_spec("soundfile") is not None
RUN_INTEGRATION = os.environ.get("W2V2_INTEGRATION") == "1"
W2, W4 = features.Wav2Vec2LayerAvgMeanStd, features.WavLMLayerAvgMeanStd
REFERENCE_ENV = {"torch": "2.16.0", "transformers": "5.27.1", "huggingface_hub": "2.8.0", "librosa": "0.11.0",
                 "soxr": "1.1.0", "soundfile": "0.14.0", "numpy": "2.4.6"}


def reference_environment():
    def v(n):
        try:
            return md.version(n)
        except md.PackageNotFoundError:
            return None
    return ({n: v(n) for n in REFERENCE_ENV} == REFERENCE_ENV
            and f"{platform.system()}-{platform.machine()}" == "Darwin-arm64")


class TestDefinition(unittest.TestCase):
    def test_checkpoint_revision_and_files(self):
        c = W4().config()
        self.assertEqual(c["model_id"], "microsoft/wavlm-base-plus")
        self.assertRegex(c["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(c["revision"], "4c66d4806a428f2e922ccfa1a962776e232d487b")
        self.assertEqual(set(c["files_sha256"]), {"config.json", "preprocessor_config.json", "pytorch_model.bin"})
        self.assertTrue(all(len(h) == 64 for h in c["files_sha256"].values()))
        self.assertEqual(c["model_class"], "transformers.WavLMModel")

    def test_only_the_backbone_differs_from_m2(self):
        a, b = W2().config(), W4().config()
        differing = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        self.assertEqual(differing, {"model_id", "revision", "files_sha256", "model_class", "processor", "architecture"})
        for k in ("audio", "hidden_states", "pooling", "dim", "feature_dtype", "inference_dtype", "device", "platform",
                  "torch_num_threads", "batch_size", "deterministic_algorithms", "versions", "config_overrides"):
            self.assertEqual(a[k], b[k], k)
        self.assertEqual(b["hidden_states"]["layers"], list(range(1, 13)))
        self.assertEqual((b["torch_num_threads"], b["batch_size"], b["device"], b["inference_dtype"]), (4, 1, "cpu", "float32"))

    def test_processor_settings_are_those_read_from_the_pinned_config(self):
        p = W4().config()["processor"]
        self.assertFalse(p["do_normalize"])                      # unlike wav2vec 2.0 Base
        self.assertTrue(p["return_attention_mask_default"])
        self.assertEqual((p["sampling_rate"], p["padding"], p["attention_mask"], p["additional_normalisation"]),
                         (16000, False, False, None))
        self.assertEqual(features.WAVLM_CONFIG_OVERRIDES,
                         {"apply_spec_augment": False, "mask_time_prob": 0.0, "mask_feature_prob": 0.0, "layerdrop": 0.0})

    def test_m4_key_differs_from_m2_and_changes_with_defining_parameters(self):
        base = W4().key()
        self.assertNotEqual(base, W2().key())
        self.assertEqual(base, W4().key())
        for kw in ({"revision": "0" * 40}, {"num_threads": 1}, {"device": "mps"}, {"layers": range(1, 12)},
                   {"file_sha256": {**features.WAVLM_FILE_SHA256, "config.json": "0" * 64}}):
            self.assertNotEqual(W4(**kw).key(), base, kw)
        ex = W4()
        ex.batch_size = 2
        self.assertNotEqual(ex.key(), base)

    def test_existing_cache_keys_are_unchanged(self):
        self.assertEqual(features.MFCCMeanStd().key(), "ff3aa9d74d89091e")
        self.assertEqual(models.REGISTRY["M3"].features, models.REGISTRY["M2"].features)
        if reference_environment():
            self.assertEqual(W2().key(), "f099afd9f952930e")
            self.assertEqual(features.CQCCMeanStd().key(), "d40e835d0b4778a2")
            self.assertEqual(W4().key(), "51ee5cb58788c308")

    def test_m4_registration_is_m2_with_the_wavlm_features(self):
        m2, m4 = models.REGISTRY["M2"], models.REGISTRY["M4"]
        self.assertEqual((m4.kind, m4.grid, m4.selection, m4.threshold_rule, m4.requires_cached_features),
                         (m2.kind, m2.grid, m2.selection, m2.threshold_rule, m2.requires_cached_features))
        self.assertEqual(m4.features, W4.name)
        self.assertIs(features.EXTRACTORS[W4.name], W4)
        lr = m4.factory(C=1.0)
        self.assertEqual((lr.max_iter, lr.seed), (2000, 42))


class TestPooling(unittest.TestCase):
    def test_pooling_matches_an_independent_computation(self):
        rng = np.random.default_rng(4)
        hs = [rng.normal(loc=l, scale=1 + l / 3, size=(199, 768)).astype(np.float32) for l in range(13)]
        hs[0] = hs[0] + 1e6                                      # hidden_states[0] must not enter
        v = features.pool_layer_average_mean_std(hs, W4().layers)
        avg = sum(h.astype(np.float64) for h in hs[1:13]) / 12.0
        mean = avg.sum(axis=0) / 199.0
        std = np.sqrt(((avg - mean) ** 2).sum(axis=0) / 199.0)    # population std (ddof = 0)
        self.assertEqual((v.shape, v.dtype), ((1536,), np.float32))
        np.testing.assert_allclose(v, np.concatenate([mean, std]), rtol=1e-6, atol=1e-6)
        self.assertLess(float(np.abs(v).max()), 1e5)


class StubWavLM(W4):
    """Replaces the network by a deterministic function of the input; counts batch sizes."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.batches = []

    def hidden_states(self, audio_batch):
        self.batches.append(len(audio_batch))
        for a in audio_batch:
            if len(a) != self.n_samples:
                raise ValueError("length")
        return [np.stack([np.outer(np.linspace(0, 1, 199), np.full(768, float(np.mean(a) - l))) for a in audio_batch])
                for l in range(13)]


@unittest.skipUnless(HAS_LIBROSA, "librosa/soundfile are only needed to read audio files")
class TestMockedExtractionAndCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import soundfile as sf
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        rng = np.random.default_rng(3)
        for name, n in (("ok_a.wav", 64000), ("ok_b.wav", 64000), ("short.wav", 63999), ("long.wav", 64001)):
            sf.write(cls.dir / name, (0.1 * rng.standard_normal(n)).astype(np.float32), 16000, subtype="FLOAT")
        cls.pool = pd.DataFrame({"audio_sha256": ["a" * 64, "b" * 64], "audio_path": ["ok_a.wav", "ok_b.wav"]})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_batch_size_one_and_no_padding_or_truncation(self):
        ex = StubWavLM()
        self.assertEqual(ex.extract(self.dir / "ok_a.wav").shape, (1536,))
        self.assertEqual(ex.batches, [1])
        for name in ("short.wav", "long.wav"):
            with self.assertRaises(ValueError):
                StubWavLM().extract(self.dir / name)

    def test_m4_never_reads_or_overwrites_an_m2_cache_file(self):
        with tempfile.TemporaryDirectory() as cache:
            m2_path = features.FeatureCache(cache)._path(W2())
            features.FeatureCache(cache).save(W2(), {s: np.full(1536, 7.0) for s in self.pool["audio_sha256"]})
            before = m2_path.read_bytes()
            ex = StubWavLM()
            X = features.build_matrix(self.pool, ex, self.dir, cache)
            self.assertEqual(ex.batches, [1, 1])                 # extracted: the M2 entry was not read
            self.assertFalse((X == 7.0).all())
            self.assertEqual(m2_path.read_bytes(), before)       # and not overwritten
            m4_path = features.FeatureCache(cache)._path(W4())
            self.assertNotEqual(m4_path, m2_path)
            self.assertEqual(sorted(p.name for p in Path(cache).iterdir()), sorted([m2_path.name, m4_path.name]))
            again = StubWavLM()
            np.testing.assert_array_equal(features.build_matrix(self.pool, again, self.dir, cache), X)
            self.assertEqual(again.batches, [])                  # warm M4 cache


class TestEngineCompatibility(unittest.TestCase):
    def test_m4_spec_runs_on_1536_d_features_with_the_lr_threshold(self):
        pool = prepare_pool(synthetic_raw())
        allow = DevelopmentAllowlist(pool["uid"])
        rng = np.random.default_rng(0)
        X = rng.normal(size=(len(pool), 1536)).astype(np.float32)
        X[:, :8] += 1.0 * pool["label_binary"].to_numpy()[:, None]
        task = splits.p0cv_tasks(pool, splits.generate_p0cv(pool, 7), 0)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows, rec = engine.run_task(pool, X, task, models.REGISTRY["M4"], allow, "repeat0", 0)
        self.assertIn(rec.chosen_params["C"], [0.01, 0.1, 1.0, 10.0])
        self.assertGreater(rec.n_oof_fake, 0)                    # binary: EER point of Real + Fake OOF scores
        self.assertTrue(np.isfinite(rec.tau) and np.isfinite(rows["raw"]).all())


@unittest.skipUnless(HAS_TORCH and RUN_INTEGRATION,
                     "checkpoint integration checks run only with W2V2_INTEGRATION=1 and torch/transformers installed")
class TestCheckpointIntegration(unittest.TestCase):
    """Real pinned checkpoint, synthetic audio only. Never downloads (local_files_only=True)."""

    @classmethod
    def setUpClass(cls):
        cls.ex = W4()
        cls.ex.load()
        t = np.arange(64000) / 16000
        rng = np.random.default_rng(1)
        cls.sigs = [(0.1 * rng.standard_normal(64000)).astype(np.float32),
                    (0.5 * np.sin(2 * np.pi * (100 * t + 400 * t ** 2))).astype(np.float32)]

    def test_model_is_frozen_in_eval_mode_without_masking(self):
        m = self.ex._model
        self.assertEqual(type(m).__name__, "WavLMModel")
        self.assertFalse(m.training)
        self.assertFalse(any(mod.training for mod in m.modules()))
        self.assertEqual(sum(p.numel() for p in m.parameters() if p.requires_grad), 0)
        self.assertFalse(m.config.apply_spec_augment)
        self.assertEqual((m.config.mask_time_prob, m.config.mask_feature_prob, m.config.layerdrop), (0.0, 0.0, 0.0))
        self.assertEqual({p.device.type for p in m.parameters()} | {str(p.dtype) for p in m.parameters()},
                         {"cpu", "torch.float32"})

    def test_processor_is_the_pinned_one(self):
        p = self.ex._processor
        self.assertEqual((p.do_normalize, p.return_attention_mask, p.sampling_rate), (False, True, 16000))
        x = p([self.sigs[0]], sampling_rate=16000, return_tensors="pt", padding=False,
              return_attention_mask=False)["input_values"][0].numpy()
        np.testing.assert_array_equal(x, self.sigs[0])          # no per-clip normalisation

    def test_shapes_and_layer_indexing(self):
        hs = self.ex.hidden_states([self.sigs[0]])
        self.assertEqual(len(hs), 13)
        self.assertTrue(all(h.shape == (1, 199, 768) for h in hs))
        self.assertFalse(np.allclose(hs[0], hs[1]))
        v = self.ex.embed([self.sigs[0]])
        self.assertEqual((v.shape, v.dtype), ((1, 1536), np.float32))
        self.assertTrue(np.isfinite(v).all())

    def test_embedding_equals_manual_pooling_of_hidden_states(self):
        hs = self.ex.hidden_states([self.sigs[1]])
        avg = np.mean(np.stack([h[0].astype(np.float64) for h in hs[1:13]]), axis=0)
        manual = np.concatenate([avg.mean(0), avg.std(0)])
        np.testing.assert_allclose(self.ex.embed([self.sigs[1]])[0], manual, rtol=1e-5, atol=1e-6)

    def test_deterministic_across_two_runs(self):
        np.testing.assert_array_equal(self.ex.embed([self.sigs[0]]), self.ex.embed([self.sigs[0]]))

    def test_all_ones_attention_mask_changes_nothing_at_batch_size_one(self):
        import torch
        model, proc = self.ex.load()
        inp = proc([self.sigs[1]], sampling_rate=16000, return_tensors="pt", padding=False)
        self.assertTrue(bool(inp["attention_mask"].all()))
        with torch.inference_mode():
            a = model(inp["input_values"], output_hidden_states=True).hidden_states
            b = model(inp["input_values"], attention_mask=inp["attention_mask"], output_hidden_states=True).hidden_states
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x.numpy(), y.numpy())

    def test_model_loads_once(self):
        m = self.ex._model
        self.ex.embed([self.sigs[0]])
        self.assertIs(self.ex.load()[0], m)


if __name__ == "__main__":
    unittest.main(verbosity=2)
