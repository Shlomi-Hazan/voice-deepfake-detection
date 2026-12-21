"""Tests for the M2 representation (frozen wav2vec 2.0, layers 1-12 averaged, mean + std).

Three groups:
  * definition and pooling tests: numpy only, run in every environment;
  * mocked tests: the model is replaced by a stub, so no weights are needed;
  * checkpoint integration tests on synthetic audio: they need torch, transformers and the
    pinned checkpoint in the local Hugging Face cache, and run only when W2V2_INTEGRATION=1
    (they never download anything: local_files_only=True).
"""
import importlib.util
import os
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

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
W = features.Wav2Vec2LayerAvgMeanStd


def fake_hidden_states(T=199, D=768, seed=0):
    rng = np.random.default_rng(seed)
    hs = [rng.normal(loc=l, scale=1 + l / 4, size=(T, D)) for l in range(13)]
    hs[0] = hs[0] + 1e6                      # hidden_states[0] must never enter the representation
    return hs


class TestDefinition(unittest.TestCase):
    def test_checkpoint_and_revision(self):
        c = W().config()
        self.assertEqual(c["model_id"], "facebook/wav2vec2-base")
        self.assertNotIn("960h", c["model_id"])
        self.assertRegex(c["revision"], r"^[0-9a-f]{40}$")
        self.assertEqual(c["revision"], "0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8")
        self.assertEqual(set(c["files_sha256"]), {"config.json", "preprocessor_config.json", "pytorch_model.bin"})
        self.assertEqual(c["model_class"], "transformers.Wav2Vec2Model")

    def test_fixed_representation_and_runtime_policy(self):
        c = W().config()
        self.assertEqual(c["hidden_states"]["layers"], list(range(1, 13)))
        self.assertEqual(c["hidden_states"]["excluded"], [0])
        self.assertEqual((c["dim"], c["feature_dtype"], c["inference_dtype"]), (1536, "float32", "float32"))
        self.assertEqual((c["device"], c["batch_size"], c["torch_num_threads"]), ("cpu", 1, 4))
        self.assertEqual(c["config_overrides"], {"apply_spec_augment": False, "mask_time_prob": 0.0,
                                                 "mask_feature_prob": 0.0, "layerdrop": 0.0})
        self.assertTrue(c["processor"]["do_normalize"])
        self.assertFalse(c["processor"]["attention_mask"])
        self.assertIn("platform", c)
        for pkg in ("torch", "transformers", "librosa", "soxr"):
            self.assertIn(pkg, c["versions"])

    def test_cache_key_changes_with_every_defining_parameter(self):
        base = W().key()
        variants = [W(revision="0" * 40), W(layers=range(1, 12)), W(layers=range(0, 13)), W(device="mps"),
                    W(num_threads=1), W(model_id="facebook/wav2vec2-base-960h"),
                    W(file_sha256={**features.W2V2_FILE_SHA256, "pytorch_model.bin": "0" * 64})]
        keys = [v.key() for v in variants]
        self.assertEqual(len(set(keys)), len(keys))
        self.assertNotIn(base, keys)
        self.assertEqual(W().key(), base)                         # deterministic
        with mock.patch.object(W, "IMPLEMENTATION_VERSION", 2):
            self.assertNotEqual(W().key(), base)
        with mock.patch.object(W, "_versions", staticmethod(lambda: {"torch": "0.0"})):
            self.assertNotEqual(W().key(), base)

    def test_m0_and_m1_definitions_are_unchanged(self):
        self.assertEqual(features.MFCCMeanStd().key(), "ff3aa9d74d89091e")
        self.assertEqual(set(features.EXTRACTORS), {"mfcc_mean_std", "cqcc_mean_std", W.name,
                                                    features.WavLMLayerAvgMeanStd.name})
        if HAS_LIBROSA:
            import librosa
            import scipy
            import soxr
            if (librosa.__version__, scipy.__version__, soxr.__version__) == ("0.11.0", "1.17.1", "1.1.0"):
                self.assertEqual(features.CQCCMeanStd().key(), "d40e835d0b4778a2")


class TestPooling(unittest.TestCase):
    def test_layers_1_to_12_averaged_then_mean_and_population_std(self):
        hs = fake_hidden_states()
        v = features.pool_layer_average_mean_std(hs, range(1, 13))
        avg = sum(hs[1:13]) / 12.0
        self.assertEqual(v.shape, (1536,))
        self.assertEqual(v.dtype, np.float32)
        np.testing.assert_allclose(v[:768], avg.mean(axis=0), rtol=1e-6)
        np.testing.assert_allclose(v[768:], avg.std(axis=0, ddof=0), rtol=1e-6)
        self.assertFalse(np.allclose(v[768:], avg.std(axis=0, ddof=1), rtol=1e-4))
        self.assertTrue(np.isfinite(v).all())
        self.assertLess(np.abs(v).max(), 1e3)                     # hidden_states[0] (+1e6) was excluded

    def test_std_of_average_differs_from_average_of_stds(self):
        hs = fake_hidden_states()
        v = features.pool_layer_average_mean_std(hs, range(1, 13))
        mean_of_stds = np.mean([h.std(axis=0) for h in hs[1:13]], axis=0)
        self.assertGreater(np.abs(v[768:] - mean_of_stds).mean(), 0.1)

    def test_equal_weights(self):
        hs = [np.zeros((5, 2))] + [np.full((5, 2), float(l)) for l in range(1, 13)]
        v = features.pool_layer_average_mean_std(hs, range(1, 13))
        np.testing.assert_allclose(v, [6.5, 6.5, 0.0, 0.0])


class StubW2V2(W):
    """Replaces the network by a deterministic function of the input; counts batch sizes."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.batches = []

    def hidden_states(self, audio_batch):
        self.batches.append(len(audio_batch))
        for a in audio_batch:
            if len(a) != self.n_samples:
                raise ValueError("length")
        out = []
        for l in range(13):
            out.append(np.stack([np.outer(np.linspace(0, 1, 199), np.full(768, float(np.mean(a) + l))) for a in audio_batch]))
        return out


@unittest.skipUnless(HAS_LIBROSA, "librosa/soundfile are only needed to read audio files")
class TestMockedExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import soundfile as sf
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        rng = np.random.default_rng(3)
        for name, n in (("ok_a.wav", 64000), ("ok_b.wav", 64000), ("short.wav", 63999), ("long.wav", 64001)):
            sf.write(cls.dir / name, (0.1 * rng.standard_normal(n)).astype(np.float32), 16000, subtype="FLOAT")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_extract_uses_batch_size_one_and_returns_1536(self):
        ex = StubW2V2()
        v = ex.extract(self.dir / "ok_a.wav")
        self.assertEqual((v.shape, v.dtype), ((1536,), np.float32))
        self.assertEqual(ex.batches, [1])

    def test_no_silent_padding_or_truncation(self):
        for name in ("short.wav", "long.wav"):
            with self.assertRaises(ValueError):
                StubW2V2().extract(self.dir / name)

    def test_feature_matrix_and_cache_work_with_the_shared_builder(self):
        pool = pd.DataFrame({"audio_sha256": ["a" * 64, "b" * 64], "audio_path": ["ok_a.wav", "ok_b.wav"]})
        with tempfile.TemporaryDirectory() as cache:
            ex = StubW2V2()
            X = features.build_matrix(pool, ex, self.dir, cache)
            self.assertEqual((X.shape, X.dtype), ((2, 1536), np.float32))
            again = StubW2V2()
            X2 = features.build_matrix(pool, again, self.dir, cache)
            self.assertEqual(again.batches, [])                   # warm cache: no extraction
            np.testing.assert_array_equal(X, X2)
            moved = StubW2V2(device="mps")                        # another device never reads this entry
            features.build_matrix(pool, moved, self.dir, cache)
            self.assertEqual(moved.batches, [1, 1])


class TestEngineCompatibility(unittest.TestCase):
    def test_m2_spec_runs_on_1536_d_features(self):
        pool = prepare_pool(synthetic_raw())
        allow = DevelopmentAllowlist(pool["uid"])
        rng = np.random.default_rng(0)
        X = rng.normal(size=(len(pool), 1536)).astype(np.float32)
        X[:, :8] += 1.0 * pool["label_binary"].to_numpy()[:, None]
        task = splits.p0cv_tasks(pool, splits.generate_p0cv(pool, 7), 0)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows, rec = engine.run_task(pool, X, task, models.REGISTRY["M2"], allow, "repeat0", 0)
        self.assertTrue(np.isfinite(rows["raw"]).all())
        self.assertIn(rec.chosen_params["C"], [0.01, 0.1, 1.0, 10.0])
        self.assertTrue(np.isfinite(rec.tau))


@unittest.skipUnless(HAS_TORCH and RUN_INTEGRATION,
                     "checkpoint integration checks run only with W2V2_INTEGRATION=1 and torch/transformers installed")
class TestCheckpointIntegration(unittest.TestCase):
    """Real pinned checkpoint, synthetic audio only. Never downloads (local_files_only=True)."""

    @classmethod
    def setUpClass(cls):
        cls.ex = W()
        cls.ex.load()
        sr = 16000
        t = np.arange(64000) / sr
        rng = np.random.default_rng(1)
        cls.sigs = [(0.1 * rng.standard_normal(64000)).astype(np.float32),
                    (0.5 * np.sin(2 * np.pi * (100 * t + 400 * t ** 2))).astype(np.float32)]

    def test_model_is_frozen_in_eval_mode_without_masking(self):
        m = self.ex._model
        self.assertFalse(m.training)
        self.assertFalse(any(mod.training for mod in m.modules()))
        self.assertFalse(any(p.requires_grad for p in m.parameters()))
        self.assertFalse(m.config.apply_spec_augment)
        self.assertEqual((m.config.mask_time_prob, m.config.mask_feature_prob, m.config.layerdrop), (0.0, 0.0, 0.0))
        self.assertFalse(hasattr(m, "quantizer"))
        self.assertEqual({p.device.type for p in m.parameters()}, {"cpu"})
        self.assertEqual(type(m).__name__, "Wav2Vec2Model")

    def test_shapes(self):
        hs = self.ex.hidden_states([self.sigs[0]])
        self.assertEqual(len(hs), 13)
        self.assertTrue(all(h.shape == (1, 199, 768) for h in hs))
        v = self.ex.embed([self.sigs[0]])
        self.assertEqual(v.shape, (1, 1536))
        self.assertTrue(np.isfinite(v).all())

    def test_embedding_equals_manual_pooling_of_hidden_states(self):
        hs = self.ex.hidden_states([self.sigs[1]])
        avg = np.mean(np.stack([h[0].astype(np.float64) for h in hs[1:13]]), axis=0)
        manual = np.concatenate([avg.mean(0), avg.std(0)])
        np.testing.assert_allclose(self.ex.embed([self.sigs[1]])[0], manual, rtol=1e-5, atol=1e-6)

    def test_deterministic_and_batch_independent(self):
        a = self.ex.embed([self.sigs[0]])
        np.testing.assert_array_equal(a, self.ex.embed([self.sigs[0]]))
        batch = self.ex.embed(self.sigs)
        single = np.vstack([self.ex.embed([s]) for s in self.sigs])
        np.testing.assert_allclose(batch, single, rtol=0, atol=1e-5)

    def test_model_loads_once(self):
        m = self.ex._model
        self.ex.embed([self.sigs[0]])
        self.assertIs(self.ex.load()[0], m)


if __name__ == "__main__":
    unittest.main(verbosity=2)
