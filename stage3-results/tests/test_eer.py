"""Unit tests for the shared EER implementation (original M0 test cases, unchanged).

Run from the repository root:  python -m unittest discover -s stage3-results/tests -v
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from eer import compute_eer, equal_error_rate  # noqa: E402


class TestEER(unittest.TestCase):
    def test_perfect_separation(self):
        self.assertAlmostEqual(equal_error_rate([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 0.0)

    def test_fully_reversed_scores(self):
        self.assertAlmostEqual(equal_error_rate([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 1.0)

    def test_identical_scores_and_ties(self):
        self.assertAlmostEqual(equal_error_rate([0, 0, 1, 1], [0.5] * 4), 0.5)

    def test_discrete_crossing_requires_interpolation(self):
        # Two real and two spoof. ROC jumps (0,0)->(0.5,0.5)->(1,1): EER 0.5.
        self.assertAlmostEqual(equal_error_rate([0, 0, 1, 1], [0.9, 0.1, 0.8, 0.2]), 0.5)

    def test_score_orientation_matters(self):
        y = [0, 0, 1, 1]
        scores = [0.1, 0.2, 0.8, 0.9]
        self.assertEqual(equal_error_rate(y, scores), 0.0)
        self.assertEqual(equal_error_rate(y, [-v for v in scores]), 1.0)

    def test_one_class_raises(self):
        for y in ([0, 0], [1, 1]):
            with self.subTest(y=y), self.assertRaisesRegex(ValueError, "both Real"):
                equal_error_rate(y, [0.1, 0.9])

    def test_invalid_inputs_raise(self):
        bad = [([0, 1], [0.2]), ([0, 2], [0.2, 0.3]), ([0, 1], [float('nan'), 0.3]), ([], [])]
        for labels, scores in bad:
            with self.subTest(labels=labels, scores=scores), self.assertRaises(ValueError):
                equal_error_rate(labels, scores)


class TestAlias(unittest.TestCase):
    def test_compute_eer_is_equal_error_rate(self):
        self.assertIs(compute_eer, equal_error_rate)


if __name__ == "__main__":
    unittest.main(verbosity=2)
