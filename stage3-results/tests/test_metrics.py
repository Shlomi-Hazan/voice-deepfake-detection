"""Tests for thresholds, undefined-metric handling, decision rates and the paired component bootstrap."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics as M  # noqa: E402


class TestUndefinedMetrics(unittest.TestCase):
    def test_eer_defined_cases(self):
        self.assertEqual(M.eer_metric([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]).value, 0.0)
        self.assertEqual(M.eer_metric([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]).value, 1.0)

    def test_real_only_and_fake_only_subsets_are_undefined_not_numbers(self):
        for y, why in (([0, 0, 0], "no Fake"), ([1, 1, 1], "no Real")):
            m = M.eer_metric(y, [0.1, 0.5, 0.9])
            self.assertIsNone(m.value)
            self.assertIn(why, m.reason)

    def test_constant_and_nonfinite_scores_are_undefined(self):
        self.assertIn("degenerate", M.eer_metric([0, 1, 0, 1], [0.5] * 4).reason)
        self.assertIn("non-finite", M.eer_metric([0, 1], [np.nan, 0.2]).reason)
        self.assertIn("empty", M.eer_metric([], []).reason)
        self.assertIn("labels", M.eer_metric([0, 2], [0.1, 0.2]).reason)

    def test_auc_undefined_for_one_class(self):
        self.assertIsNone(M.auc_metric([0, 0], [0.1, 0.2]).value)

    def test_rate_keeps_counts_and_is_undefined_for_zero_n(self):
        self.assertEqual(M.rate(3, 4)["rate"], 0.75)
        r = M.rate(0, 0)
        self.assertIsNone(r["rate"])
        self.assertEqual((r["k"], r["n"]), (0, 0))

    def test_decision_rates_undefined_without_the_class(self):
        self.assertIsNone(M.miss_rate([0, 0], [1.0, -1.0])["rate"])
        self.assertIsNone(M.false_alarm_rate([1, 1], [1.0, -1.0])["rate"])
        self.assertIsNone(M.dominant_error([0, 0], [1.0, -1.0])["dominant"])


class TestThresholdsAndDirection(unittest.TestCase):
    def test_higher_score_means_more_fake_eer_point(self):
        y = np.array([0] * 50 + [1] * 50)
        s = np.concatenate([np.linspace(-2, 0, 50), np.linspace(0.01, 2, 50)])
        tau = M.eer_point_threshold(y, s)
        self.assertTrue(-0.2 < tau < 0.2)
        # flipped labels (Fake low) put the operating point where reals are above: direction matters
        flipped = M.eer_metric(1 - y, s).value
        self.assertEqual(flipped, 1.0)

    def test_eer_point_threshold_undefined_cases(self):
        for y, s in (([0, 0, 0], [0.1, 0.2, 0.3]), ([0, 1, 0, 1], [0.5] * 4), ([0, 1], [np.nan, 1.0])):
            with self.assertRaises(M.Undefined):
                M.eer_point_threshold(y, s)

    def test_real_quantile_threshold(self):
        real = np.arange(100, dtype=float)
        self.assertAlmostEqual(M.real_quantile_threshold(real, 0.95), np.quantile(real, 0.95))
        with self.assertRaises(M.Undefined):
            M.real_quantile_threshold(np.arange(10.0))            # too few for a 5% rule
        with self.assertRaises(M.Undefined):
            M.real_quantile_threshold(np.ones(50))                 # degenerate

    def test_iqr_and_zero_spread(self):
        self.assertAlmostEqual(M.real_iqr(np.arange(101.0)), 50.0)
        with self.assertRaises(M.Undefined):
            M.real_iqr(np.ones(20))
        with self.assertRaises(M.Undefined):
            M.real_iqr([1.0, 2.0])

    def test_alignment_equalises_decision_points_before_pooling(self):
        # two folds whose score scales are shifted by 10; each fold's own tau separates its classes perfectly
        y = np.array([0, 0, 1, 1])
        fold_a, tau_a = np.array([9.0, 9.5, 10.5, 11.0]), 10.0
        fold_b, tau_b = np.array([-1.0, -0.5, 0.5, 1.0]), 0.0
        raw = np.concatenate([fold_a, fold_b])
        yy = np.concatenate([y, y])
        self.assertGreater(M.eer_metric(yy, raw).value, 0.0)                     # raw pooling mixes the scales
        aligned = np.concatenate([M.align(fold_a, tau_a), M.align(fold_b, tau_b)])
        self.assertEqual(M.eer_metric(yy, aligned).value, 0.0)
        self.assertEqual(M.miss_rate(yy, aligned)["rate"], 0.0)
        self.assertEqual(M.false_alarm_rate(yy, aligned)["rate"], 0.0)

    def test_decision_is_flagged_at_or_above_zero(self):
        y = np.array([0, 1])
        self.assertEqual(M.false_alarm_rate(y, np.array([0.0, 0.0]))["k"], 1)      # aligned >= 0 flags Fake
        self.assertEqual(M.miss_rate(y, np.array([-1e-9, -1e-9]))["k"], 1)

    def test_iqr_sensitivity_scaling(self):
        raw = np.array([2.0, 4.0])
        np.testing.assert_allclose(M.align(raw, 1.0, 2.0), [0.5, 1.5])


def _dataset(seed=0, n_comp=40):
    """Two datasets of components with 2-3 clips each; the model signal is informative but noisy."""
    rng = np.random.default_rng(seed)
    comps, ds, y = [], [], []
    for d, name in enumerate(("A", "B")):
        for c in range(n_comp):
            for _ in range(rng.integers(2, 4)):
                comps.append(f"{name}{c}")
                ds.append(name)
                y.append(int(rng.integers(0, 2)))
    y = np.array(y)
    s = y * 1.0 + rng.normal(0, 0.8, len(y))
    return y, s, np.array(comps), np.array(ds)


class TestBootstrap(unittest.TestCase):
    def test_default_resample_count_matches_contract(self):
        self.assertEqual(M.DEFAULT_BOOTSTRAP_B, 2000)

    def test_pairing_identical_models_give_exactly_zero(self):
        y, s, comps, ds = _dataset()
        r = M.paired_bootstrap_delta_eer(y, s, s, comps, ds, B=200, seed=1)
        self.assertEqual((r["delta_eer"], r["ci_low"], r["ci_high"]), (0.0, 0.0, 0.0))   # only true if indices are shared

    def test_pairing_with_two_different_score_vectors(self):
        # s_new is a different vector (monotone transform of s_ref) so its EER is identical on ANY common
        # resample. Delta is exactly 0 in every replicate only if both models are evaluated on the same indices.
        y, s, comps, ds = _dataset()
        s_new = 3.0 * s + 5.0
        self.assertFalse(np.array_equal(s_new, s))
        r = M.paired_bootstrap_delta_eer(y, s_new, s, comps, ds, B=300, seed=4)
        self.assertEqual((r["delta_eer"], r["ci_low"], r["ci_high"]), (0.0, 0.0, 0.0))
        # a genuinely different ranking gives a non-degenerate CI, so the zero above is not vacuous
        other = np.random.default_rng(11).normal(size=len(s))
        r2 = M.paired_bootstrap_delta_eer(y, other, s, comps, ds, B=300, seed=4)
        self.assertGreater(r2["ci_high"] - r2["ci_low"], 0.0)

    def test_better_model_gives_negative_delta(self):
        y, s, comps, ds = _dataset()
        better = y * 3.0 + np.random.default_rng(5).normal(0, 0.3, len(y))
        r = M.paired_bootstrap_delta_eer(y, better, s, comps, ds, B=300, seed=2)
        self.assertLess(r["delta_eer"], 0)
        self.assertLess(r["ci_high"], 0)
        self.assertEqual(M.read_delta_ci(r["ci_low"], r["ci_high"]), "evidence for")

    def test_sampling_is_deterministic_and_seed_dependent(self):
        y, s, comps, ds = _dataset()
        t = s + np.random.default_rng(9).normal(0, 0.5, len(s))
        a = M.paired_bootstrap_delta_eer(y, t, s, comps, ds, B=100, seed=7)
        b = M.paired_bootstrap_delta_eer(y, t, s, comps, ds, B=100, seed=7)
        c = M.paired_bootstrap_delta_eer(y, t, s, comps, ds, B=100, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual((a["ci_low"], a["ci_high"]), (c["ci_low"], c["ci_high"]))

    def test_resampling_keeps_components_whole_and_stays_within_dataset(self):
        _, _, comps, ds = _dataset()
        res = M.ComponentResampler(comps, ds)
        rng = np.random.default_rng(3)
        for _ in range(20):
            idx = res.sample(rng)
            sizes = {c: (comps == c).sum() for c in set(comps)}
            drawn = {c: (comps[idx] == c).sum() for c in set(comps[idx])}
            for c, n in drawn.items():
                self.assertEqual(n % sizes[c], 0, "a component was split")      # whole-component draws only
            for name in ("A", "B"):                                             # within-dataset: number of draws preserved
                n_comp = len(set(comps[ds == name]))
                draws = sum(n // sizes[c] for c, n in drawn.items() if c.startswith(name))
                self.assertEqual(draws, n_comp)

    def test_undefined_when_class_missing_and_invalid_resamples_counted(self):
        y, s, comps, ds = _dataset()
        r = M.paired_bootstrap_delta_eer(np.zeros_like(y), s, s, comps, ds, B=10, seed=1)
        self.assertIsNone(r["delta_eer"])
        self.assertIn("Fake", r["undefined_reason"])
        # a single Fake component: many resamples contain no Fake and are counted, not hidden
        y2 = np.zeros(len(y), dtype=int)
        y2[comps == "A0"] = 1
        s2 = y2 + np.random.default_rng(1).normal(0, 0.5, len(y2))
        r2 = M.paired_bootstrap_delta_eer(y2, s2, s2 + 0.1 * np.arange(len(s2)) / len(s2), comps, ds, B=200, seed=1)
        self.assertGreater(r2["n_invalid"], 0)
        self.assertEqual(r2["n_valid"] + r2["n_invalid"], 200)

    def test_mismatched_inputs_rejected(self):
        y, s, comps, ds = _dataset()
        with self.assertRaises(ValueError):
            M.paired_bootstrap_delta_eer(y, s[:-1], s, comps, ds, B=5)

    def test_reading_rule(self):
        self.assertEqual(M.read_delta_ci(-0.2, -0.01), "evidence for")
        self.assertEqual(M.read_delta_ci(-0.1, 0.1), "inconclusive")
        self.assertEqual(M.read_delta_ci(0.01, 0.2), "evidence against")
        self.assertEqual(M.read_delta_ci(0.01, 0.2, two_sided=True), "supports (M_new worse)")
        self.assertEqual(M.read_delta_ci(None, None), "undefined")

    def test_single_eer_ci_contains_point(self):
        y, s, comps, ds = _dataset()
        r = M.bootstrap_eer_ci(y, s, comps, ds, B=200, seed=1)
        self.assertLessEqual(r["ci_low"], r["eer"] + 0.1)
        self.assertGreaterEqual(r["ci_high"], r["eer"] - 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
