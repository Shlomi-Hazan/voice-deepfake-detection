"""Tests for the M1 CQCC extractor on synthetic 4-second signals (no course data)."""
import importlib.util
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import features  # noqa: E402

HAS_LIBROSA = importlib.util.find_spec("librosa") is not None
SR, N = 16000, 64000


def noise(seed=0):
    return np.random.default_rng(seed).normal(0, 0.1, N).astype(np.float32)


@unittest.skipUnless(HAS_LIBROSA, "librosa is only installed in the experiment environment")
class TestCQCC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ex = features.CQCCMeanStd()

    def test_approved_frequency_configuration(self):
        f = self.ex.frequencies()
        self.assertEqual(f.size, 864)
        self.assertAlmostEqual(f[0], 15.625)
        self.assertAlmostEqual(f[96] / f[0], 2.0)
        kw = self.ex.vqt_kwargs()
        self.assertEqual((kw["hop_length"], kw["bins_per_octave"], kw["n_bins"]), (128, 96, 864))
        self.assertIsNone(kw["gamma"])                                          # librosa's 228.7 * alpha, not 3.30 Hz
        self.assertEqual((kw["filter_scale"], kw["tuning"]), (1, 0.0))

    def test_window_lengths_and_nyquist(self):
        from librosa.filters import wavelet_lengths
        f = self.ex.frequencies()
        L, cutoff = wavelet_lengths(freqs=f, sr=SR, filter_scale=1, gamma=None, window="hann")
        self.assertLess(cutoff, SR / 2)
        np.testing.assert_allclose([L[0], L[432], L[863]], [9069.8, 3805.9, 271.2], atol=0.1)
        self.assertLess(L.max(), N)                                             # no window longer than the clip

    def test_vqt_shape_finite_deterministic_without_warnings(self):
        import librosa
        y = noise()
        with warnings.catch_warnings():
            warnings.simplefilter("error")                                      # any librosa warning fails the test
            C = librosa.vqt(y, **self.ex.vqt_kwargs())
        self.assertEqual(C.shape, (864, 1 + N // 128))
        self.assertTrue(np.isfinite(C).all())
        np.testing.assert_array_equal(C, librosa.vqt(y, **self.ex.vqt_kwargs()))

    def test_hop_is_not_changed_click_alignment(self):
        import librosa
        y = np.zeros(N, np.float32)
        pos = (8000, 32000, 56000)
        y[list(pos)] = 1.0
        C = np.abs(librosa.vqt(y, **self.ex.vqt_kwargs()))
        for lo in (200, 400, 800):                                             # several octaves (different internal rates)
            e = C[lo:lo + 96].mean(axis=0)
            for p in pos:
                w = slice(p // 128 - 40, p // 128 + 40)
                self.assertEqual(int(np.argmax(e[w])) + w.start, p // 128)

    def test_frequency_alignment_sine_peaks_at_its_bin(self):
        import librosa
        f = self.ex.frequencies()
        t = np.arange(N) / SR
        for k in (0, 432, 863):
            C = np.abs(librosa.vqt((0.1 * np.sin(2 * np.pi * f[k] * t)).astype(np.float32), **self.ex.vqt_kwargs()))
            self.assertEqual(int(np.argmax(C[:, 200:300].mean(axis=1))), k)

    def test_uniform_grid_is_inside_the_cqt_range(self):
        f, g = self.ex.frequencies(), self.ex.uniform_grid()
        self.assertAlmostEqual(g[1] - g[0], 15.625 / 16)
        self.assertGreaterEqual(g[0], f[0])
        self.assertLessEqual(g[-1], f[-1])
        self.assertEqual(g.size, 8118)

    def test_coefficients_and_pooled_vector(self):
        cc = self.ex.coefficients(noise(1))
        self.assertEqual(cc.shape, (20, 501))
        self.assertTrue(np.isfinite(cc).all())
        np.testing.assert_array_equal(cc, self.ex.coefficients(noise(1)))
        with tempfile.TemporaryDirectory() as d:
            import soundfile as sf
            path = Path(d) / "x.wav"
            sf.write(path, noise(1), SR, subtype="FLOAT")
            v = self.ex.extract(path)
        self.assertEqual(v.shape, (40,))
        self.assertTrue(np.isfinite(v).all())
        np.testing.assert_allclose(v[20:], np.std(cc, axis=1, ddof=0), rtol=1e-6)
        self.assertTrue((v[20:] >= 0).all())

    def test_spectral_tilt_shows_up_in_low_coefficients(self):
        # sanity of the cepstral axis: a low-pass signal and white noise differ mainly in C1 (spectral slope)
        from scipy.signal import lfilter
        white = noise(2)
        lowpass = lfilter([1.0], [1.0, -0.95], white).astype(np.float32)
        a, b = self.ex.coefficients(white).mean(axis=1), self.ex.coefficients(lowpass).mean(axis=1)
        self.assertGreater(abs(a[1] - b[1]), abs(a[10] - b[10]))

    def test_config_and_cache_key(self):
        c = self.ex.config()
        for k in ("vqt", "uniform_resampling", "librosa", "scipy", "soxr", "coefficients", "aggregation"):
            self.assertIn(k, c)
        self.assertIsNone(c["deltas"])
        self.assertNotEqual(self.ex.key(), features.MFCCMeanStd().key())
        self.assertNotEqual(self.ex.key(), features.CQCCMeanStd(d=8).key())

    def test_cache_key_changes_with_the_recorded_soxr_version(self):
        import soxr
        from unittest import mock
        self.assertEqual(self.ex.config()["soxr"], soxr.__version__)
        before = self.ex.key()
        with mock.patch.object(soxr, "__version__", soxr.__version__ + ".test"):
            self.assertEqual(self.ex.config()["soxr"], soxr.__version__)
            changed = self.ex.key()
        self.assertNotEqual(before, changed)
        self.assertEqual(self.ex.key(), before)


class TestCQCCDefinition(unittest.TestCase):
    def test_registered_without_librosa_import(self):
        self.assertIn("cqcc_mean_std", features.EXTRACTORS)
        ex = features.CQCCMeanStd()
        self.assertEqual((ex.fmin, ex.n_bins, ex.hop, ex.n_coeff, ex.d, ex.eps), (15.625, 864, 128, 20, 16, 1e-10))


if __name__ == "__main__":
    unittest.main(verbosity=2)
