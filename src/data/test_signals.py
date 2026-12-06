import unittest

import numpy as np
import pandas as pd

from src.data.signals import build_confidence


class ConfidenceTests(unittest.TestCase):
    def test_schemes_return_distinct_float32_weights_in_input_order(self):
        hours = np.array([1000.0, 0.0, 2.0, 10.0], dtype=np.float32)
        df = pd.DataFrame({"hours": hours})

        results = {
            scheme: build_confidence(df, scheme=scheme, alpha=2.0)
            for scheme in ("binary", "log", "linear", "capped")
        }

        for result in results.values():
            self.assertEqual(result.dtype, np.float32)
            self.assertEqual(result.shape, hours.shape)
            self.assertTrue((result > 0).all())

        for left, right in (
            ("binary", "log"),
            ("binary", "linear"),
            ("binary", "capped"),
            ("log", "linear"),
            ("log", "capped"),
            ("linear", "capped"),
        ):
            self.assertFalse(np.array_equal(results[left], results[right]))

        np.testing.assert_allclose(results["binary"], 3.0)
        np.testing.assert_allclose(
            results["log"], 1.0 + 2.0 * np.log1p(hours)
        )
        np.testing.assert_allclose(results["linear"], 1.0 + 2.0 * hours)
        np.testing.assert_allclose(
            results["capped"], 1.0 + 2.0 * np.log1p(np.minimum(hours, 100.0))
        )

    def test_rejects_unknown_scheme_and_invalid_hours(self):
        with self.assertRaisesRegex(ValueError, "scheme"):
            build_confidence(pd.DataFrame({"hours": [1.0]}), scheme="unknown")
        with self.assertRaisesRegex(ValueError, "hours"):
            build_confidence(pd.DataFrame({"hours": [-1.0]}))


if __name__ == "__main__":
    unittest.main()
