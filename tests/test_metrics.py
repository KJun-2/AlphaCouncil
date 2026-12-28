"""Offline contract checks for AlphaCouncil's deterministic calculations."""

import unittest
from math import inf, nan

from src.alphacouncil.metrics import annual_metrics, price_metrics


class PriceMetricsTests(unittest.TestCase):
    def test_missing_windows(self):
        keys = {"sma20", "sma60", "rsi14", "return63", "vol63", "mdd63"}
        self.assertEqual(price_metrics([]), dict.fromkeys(keys))
        for key, length in (("rsi14", 15), ("sma20", 20), ("sma60", 60),
                            ("return63", 64), ("vol63", 64), ("mdd63", 64)):
            with self.subTest(key=key):
                self.assertIsNone(price_metrics([10.0] * (length - 1))[key])
                self.assertIsNotNone(price_metrics([10.0] * length)[key])

    def test_flat_series(self):
        self.assertEqual(price_metrics([20.0] * 64), {
            "sma20": 20.0, "sma60": 20.0, "rsi14": 50.0,
            "return63": 0.0, "vol63": 0.0, "mdd63": 0.0,
        })

    def test_trailing_sma_and_one_sided_rsi(self):
        rising = [float(n) for n in range(1, 65)]
        metrics = price_metrics(rising)
        self.assertEqual(metrics["sma20"], 54.5)
        self.assertEqual(metrics["sma60"], 34.5)
        self.assertEqual(metrics["rsi14"], 100.0)
        self.assertEqual(metrics["mdd63"], 0.0)
        self.assertEqual(price_metrics(rising[::-1])["rsi14"], 0.0)

    def test_rsi_uses_wilder_smoothing_after_seed(self):
        # Seed averages are each 0.5. A gain of 1 yields 7.5 / (7.5 + 6.5).
        closes = [10.0, 11.0] * 7 + [10.0]
        self.assertAlmostEqual(price_metrics(closes)["rsi14"], 50.0)
        self.assertAlmostEqual(price_metrics(closes + [11.0])["rsi14"], 750 / 14)

    def test_single_loss_in_window_excludes_earlier_peak(self):
        # 63 returns with one -0.5 yield a sample standard deviation of 0.5/sqrt(63).
        metrics = price_metrics([1000.0, 100.0] + [50.0] * 63)
        self.assertAlmostEqual(metrics["return63"], -0.5)
        self.assertAlmostEqual(metrics["vol63"], 1.0)
        self.assertAlmostEqual(metrics["mdd63"], -0.5)

    def test_drawdown_uses_running_peak_even_after_recovery(self):
        metrics = price_metrics([50.0, 100.0, 75.0] + [125.0] * 61)
        self.assertAlmostEqual(metrics["mdd63"], -0.25)
        self.assertAlmostEqual(metrics["return63"], 1.5)

    def test_invalid_prices_are_not_silently_dropped(self):
        for invalid in (0.0, -1.0, nan, inf, -inf):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                price_metrics([1.0, invalid, 2.0])


class AnnualMetricsTests(unittest.TestCase):
    def test_fiscal_year_multiples_and_growth(self):
        self.assertEqual(annual_metrics(60, 5, 200, 10, 125, 100),
                         {"per_fy": 12.0, "pbr_fy": 3.0, "revenue_yoy": 0.25})

    def test_missing_price_preserves_revenue_decline(self):
        self.assertEqual(annual_metrics(None, 2, 200, 10, 0, 100),
                         {"per_fy": None, "pbr_fy": None, "revenue_yoy": -1.0})

    def test_invalid_denominators_do_not_create_multiples(self):
        for invalid in (None, 0.0, -1.0, nan, inf):
            with self.subTest(invalid=invalid):
                result = annual_metrics(60, invalid, invalid, 10, 125, invalid)
                self.assertEqual(result, dict.fromkeys(("per_fy", "pbr_fy", "revenue_yoy")))
                self.assertIsNone(annual_metrics(60, 5, 200, invalid, 125, 100)["pbr_fy"])

    def test_incomplete_revenue_preserves_multiples(self):
        for invalid in (None, -1.0, nan, inf):
            with self.subTest(invalid=invalid):
                self.assertEqual(annual_metrics(60, 5, 200, 10, invalid, 100),
                                 {"per_fy": 12.0, "pbr_fy": 3.0, "revenue_yoy": None})
