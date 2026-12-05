"""Pricing invariants: closed-form vs reference oracle, round-trip, monotonicity, edge cases."""
import unittest

import _setup  # noqa: F401
import numpy as np

from illiq.pricing import (BenchmarkCurve, modified_duration, price_from_yield, price_from_yield_reference,
                           yield_from_price)


class TestPricing(unittest.TestCase):
    def test_par_bond_on_coupon_date_prices_at_100(self):
        for freq in (1, 2, 4):
            p = price_from_yield(0.08, 5.0, 0.08, freq)
            self.assertAlmostEqual(float(p[0]), 100.0, places=9)

    def test_zero_coupon_closed_form(self):
        p = price_from_yield(0.07, 3.0, 0.0, 2)[0]
        self.assertAlmostEqual(p, 100 * 1.035 ** -6, places=9)

    def test_closed_form_matches_reference_oracle_exactly_enough(self):
        rng = np.random.default_rng(1)
        n = 20000
        y = rng.uniform(-0.01, 0.6, n)
        ttm = rng.uniform(0.003, 30, n)
        c = rng.uniform(0, 0.2, n)
        f = rng.choice([1, 2, 4, 12], n).astype(float)
        for clean in (True, False):
            a = price_from_yield(y, ttm, c, f, clean=clean)
            b = price_from_yield_reference(y, ttm, c, f, clean=clean)
            self.assertLess(np.max(np.abs(a - b)), 1e-7)

    def test_zero_yield_and_exact_coupon_multiples(self):
        p = price_from_yield([0.0], [2.0], [0.06], [2])[0]
        self.assertAlmostEqual(p, 112.0, places=9)  # 4 coupons of 3 + 100

    def test_price_strictly_decreasing_in_yield(self):
        ys = np.linspace(0.0, 0.5, 200)
        p = price_from_yield(ys, 6.37, 0.09, 2)
        self.assertTrue(np.all(np.diff(p) < 0))

    def test_yield_price_round_trip(self):
        rng = np.random.default_rng(2)
        y = rng.uniform(0.01, 0.4, 5000)
        ttm = rng.uniform(0.05, 15, 5000)
        c = rng.uniform(0, 0.15, 5000)
        f = rng.choice([1, 2, 4], 5000).astype(float)
        y2 = yield_from_price(price_from_yield(y, ttm, c, f), ttm, c, f)
        self.assertLess(np.max(np.abs(y - y2)), 1e-9)

    def test_unattainable_or_corrupt_prices_return_nan_not_garbage(self):
        out = yield_from_price([1e6, -3.0, np.nan, np.inf], 4.3, 0.08, 2)
        self.assertTrue(np.all(np.isnan(out)))

    def test_matured_bond_raises(self):
        with self.assertRaises(ValueError):
            price_from_yield(0.05, 0.0, 0.05, 2)
        with self.assertRaises(ValueError):
            price_from_yield(0.05, -1.0, 0.05, 2)

    def test_clean_price_pulls_to_par_without_accrual_jump(self):
        # just after a coupon (accrued ~ 0) vs just before the next (accrued ~ full coupon)
        just_after = price_from_yield(0.08, 5.0 - 1e-6 + 0.0, 0.08, 2, clean=False)[0]
        clean_before = price_from_yield(0.08, 4.5 + 1e-6, 0.08, 2)[0]
        self.assertAlmostEqual(clean_before, 100.0, places=3)
        self.assertGreater(just_after, 99.0)

    def test_duration_positive_and_bounded_by_maturity(self):
        d = modified_duration(0.08, 7.0, 0.08, 2)[0]
        self.assertTrue(0 < d < 7.0)

    def test_benchmark_curve_bounds_checked(self):
        c = BenchmarkCurve(np.zeros(10))
        with self.assertRaises(ValueError):
            c.yield_at(5.0, 10)
        with self.assertRaises(ValueError):
            c.yield_at(5.0, -1)


if __name__ == "__main__":
    unittest.main()
