"""Conformal invariants: finite-sample coverage, nesting, Mondrian fallback, ACI bound."""
import math
import unittest

import _setup  # noqa: F401
import numpy as np

from illiq.conformal import AdaptiveConformal, MondrianConformal, conformal_quantile


class TestConformalQuantile(unittest.TestCase):
    def test_index_convention(self):
        s = np.arange(1.0, 100.0)  # n = 99
        self.assertEqual(conformal_quantile(s, 0.9), 90.0)  # ceil(100*0.9) = 90th smallest
        self.assertEqual(conformal_quantile(s, 0.999), math.inf)  # k = 100 > n
        self.assertEqual(conformal_quantile(s, 1.0), math.inf)
        self.assertEqual(conformal_quantile(s, 0.0), -math.inf)
        self.assertEqual(conformal_quantile(np.array([]), 0.9), math.inf)

    def test_monotone_in_level(self):
        rng = np.random.default_rng(0)
        s = np.sort(rng.exponential(size=500))
        qs = [conformal_quantile(s, L) for L in np.linspace(0.01, 0.999, 100)]
        self.assertTrue(all(a <= b for a, b in zip(qs, qs[1:])))

    def test_finite_sample_coverage_is_exact_for_exchangeable_scores(self):
        """P(cover) = ceil((n+1)L)/(n+1) exactly for continuous iid scores."""
        rng = np.random.default_rng(3)
        n, L, trials = 99, 0.9, 30000
        cal = np.sort(rng.standard_t(5, size=(trials, n)) ** 2, axis=1)
        test = rng.standard_t(5, size=trials) ** 2
        q = cal[:, math.ceil((n + 1) * L) - 1]
        cov = np.mean(test <= q)
        self.assertAlmostEqual(cov, math.ceil((n + 1) * L) / (n + 1), delta=0.006)
        self.assertGreaterEqual(cov, L - 0.006)


class TestMondrian(unittest.TestCase):
    def test_small_group_falls_back_to_global(self):
        rng = np.random.default_rng(0)
        scores = np.concatenate([rng.exponential(size=500), rng.exponential(size=5) * 100])
        groups = np.concatenate([np.zeros(500, int), np.ones(5, int)])
        m = MondrianConformal(min_group=40).fit(scores, groups)
        self.assertEqual(m.quantile(0.9, 1), m.quantile(0.9, None))  # group 1 too small
        self.assertNotEqual(m.quantile(0.9, 0), math.inf)

    def test_group_conditional_coverage(self):
        rng = np.random.default_rng(5)
        n = 4000
        g = rng.integers(0, 2, n)
        scale = np.where(g == 0, 1.0, 5.0)
        s_cal = np.abs(rng.normal(size=n)) * scale
        m = MondrianConformal().fit(s_cal, g)
        g_t = rng.integers(0, 2, 20000)
        s_t = np.abs(rng.normal(size=20000)) * np.where(g_t == 0, 1.0, 5.0)
        hit = s_t <= m.quantiles(0.9, g_t)
        for k in (0, 1):
            self.assertAlmostEqual(hit[g_t == k].mean(), 0.9, delta=0.02)

    def test_regression_intervals_stay_nested_when_small_group_cannot_resolve_level(self):
        """Bug found by the engine nesting test: a heavy-tailed small cell fell back to the
        (lighter) global quantile at high levels, so q_0.99 < q_0.95 for that cell."""
        rng = np.random.default_rng(8)
        big = np.abs(rng.normal(size=5000))
        small = np.abs(rng.normal(size=60)) * 10.0  # heavy cell, n=60 cannot resolve 0.99
        m = MondrianConformal(min_group=40).fit(np.concatenate([big, small]),
                                                np.concatenate([np.zeros(5000, int), np.ones(60, int)]))
        qs = [m.quantile(L, 1) for L in np.linspace(0.05, 0.999, 120)]
        self.assertTrue(all(a <= b + 1e-12 for a, b in zip(qs, qs[1:])))

    def test_nonfinite_scores_are_dropped(self):
        m = MondrianConformal().fit(np.array([1.0, np.nan, 2.0, np.inf]), np.zeros(4, int))
        self.assertEqual(m.n_calibration, 2)


class TestAdaptiveConformal(unittest.TestCase):
    def _run(self, scores, level, gamma, calib):
        aci = AdaptiveConformal(calib, level, gamma=gamma, window=1000)
        errs = [0.0 if aci.step(float(s))[1] else 1.0 for s in scores]
        return float(np.mean(errs))

    def test_long_run_miss_rate_within_proven_bound_under_abrupt_shift(self):
        rng = np.random.default_rng(1)
        calib = np.abs(rng.normal(size=1000))
        T = 6000
        scores = np.abs(rng.normal(size=T)) * np.where(np.arange(T) < 2000, 1.0, 4.0)
        level, gamma = 0.9, 0.01
        miss = self._run(scores, level, gamma, calib)
        bound = (max(1 - level, level) + gamma) / (gamma * T)
        self.assertLessEqual(abs(miss - (1 - level)), bound + 1e-12)

    def test_bound_holds_for_adversarial_monotone_drift(self):
        rng = np.random.default_rng(2)
        calib = np.abs(rng.normal(size=500))
        T = 5000
        scores = np.abs(rng.normal(size=T)) * np.linspace(1, 20, T)
        miss = self._run(scores, 0.95, 0.02, calib)
        bound = (max(0.05, 0.95) + 0.02) / (0.02 * T)
        self.assertLessEqual(abs(miss - 0.05), bound + 1e-12)

    def test_static_conformal_fails_where_aci_succeeds(self):
        rng = np.random.default_rng(4)
        calib = np.abs(rng.normal(size=2000))
        q_static = conformal_quantile(np.sort(calib), 0.9)
        shifted = np.abs(rng.normal(size=4000)) * 3.0
        static_cov = float(np.mean(shifted <= q_static))
        aci_cov = 1.0 - self._run(shifted, 0.9, 0.01, calib)
        self.assertLess(static_cov, 0.6)
        self.assertAlmostEqual(aci_cov, 0.9, delta=0.02)

    def test_invalid_level_rejected(self):
        with self.assertRaises(ValueError):
            AdaptiveConformal(np.ones(10), 1.0)


if __name__ == "__main__":
    unittest.main()
