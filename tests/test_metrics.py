import unittest

import numpy as np

from leo.metrics import summarize


class TestSummarize(unittest.TestCase):
    def test_invalid_probability_rows_are_rejected(self):
        for row in ([0.0, 0.0], [np.nan, 1.0], [np.inf, 1.0], [-0.1, 1.1], [1e308, 1e308]):
            with self.subTest(row=row):
                with self.assertRaisesRegex(ValueError, "probabilities"):
                    summarize(np.array([row]), np.array([1]))

    def test_valid_unnormalized_rows_are_still_supported(self):
        result = summarize(np.array([[0.0, 4.0], [3.0, 1.0]]), np.array([1, 0]))
        self.assertEqual(result["accuracy"], 1.0)
        self.assertAlmostEqual(result["mean_confidence"], 0.875)
        self.assertTrue(all(np.isfinite(value) for value in result.values()))


if __name__ == "__main__":
    unittest.main()
