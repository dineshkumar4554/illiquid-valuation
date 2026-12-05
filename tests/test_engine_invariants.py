"""System invariants of the valuation engine, verified on a small synthetic market."""
import copy
import dataclasses
import unittest

import _setup  # noqa: F401
import numpy as np

from illiq import evaluation as E
from illiq.engine import IlliquidValuationEngine, WINSOR
from illiq.events import print_events
from illiq.synthetic import generate_market
from illiq.types import BondTable, TradeLog

LEVELS = (0.5, 0.8, 0.9, 0.95, 0.99)


class EngineCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market, cls.truth = generate_market(seed=3, n_bonds=1500, n_days=300, split_day=200)
        cls.eng = IlliquidValuationEngine().fit(cls.market)
        cls.ev = E.holdout_events(cls.market)


class TestIntervalInvariants(EngineCase):
    def test_nesting_ordering_and_positivity(self):
        r = self.eng.value(self.ev.bond, self.ev.day, self.ev.prev_day, self.ev.prev_price, levels=LEVELS)
        self.assertTrue(np.all(np.isfinite(r.price)) and np.all(r.price > 0))
        prev_lo, prev_hi = r.price, r.price
        for L in LEVELS:  # increasing level => weakly wider, nested around the point estimate
            self.assertTrue(np.all(r.lo[L] <= prev_lo + 1e-12), L)
            self.assertTrue(np.all(r.hi[L] >= prev_hi - 1e-12), L)
            self.assertTrue(np.all(r.lo[L] <= r.price + 1e-12) and np.all(r.price <= r.hi[L] + 1e-12))
            self.assertTrue(np.all(np.isfinite(r.lo[L])) and np.all(np.isfinite(r.hi[L])))
            prev_lo, prev_hi = r.lo[L], r.hi[L]

    def test_holdout_coverage_close_to_nominal(self):
        for L in (0.8, 0.9, 0.95):
            r = self.eng.value(self.ev.bond, self.ev.day, self.ev.prev_day, self.ev.prev_price, levels=(L,))
            cov = np.mean((self.ev.price >= r.lo[L] - 0.005) & (self.ev.price <= r.hi[L] + 0.005))
            self.assertAlmostEqual(cov, L, delta=0.035, msg=f"level {L}")

    def test_price_space_coverage_equals_score_space_coverage(self):
        """Monotone z -> price map: coverage is invariant to the transform (up to tick rounding)."""
        L = 0.9
        comp = self.eng.components(self.ev.bond, self.ev.day, self.ev.prev_day, self.ev.prev_price)
        z_label = self.eng.price_to_z(self.ev.bond, self.ev.day, self.ev.price)
        z_cov = np.mean(np.abs(z_label - comp.centre) / comp.sigma_f <= self.eng.conformal.quantiles(L, comp.group))
        r = self.eng.value(self.ev.bond, self.ev.day, self.ev.prev_day, self.ev.prev_price, levels=(L,))
        p_cov = np.mean((self.ev.price >= r.lo[L] - 0.005) & (self.ev.price <= r.hi[L] + 0.005))
        self.assertAlmostEqual(z_cov, p_cov, delta=0.01)

    def test_beats_naive_baselines_on_accuracy_and_calibration(self):
        res = E.evaluate_calm(self.eng, self.market, self.truth)
        mae = res["mae_vs_true_price"]
        self.assertLess(mae["fused (ours)"], mae["model_only"])
        self.assertLess(mae["fused (ours)"], mae["carry_last_spread"])
        self.assertLess(res["calibration_curve"]["ece_conformal"], res["calibration_curve"]["ece_gaussian"])
        self.assertLess(res["calibration_curve"]["ece_conformal"], 0.03)


class TestDeterminismAndParity(EngineCase):
    def test_refit_is_bitwise_deterministic(self):
        e2 = IlliquidValuationEngine().fit(self.market)
        a = self.eng.value(self.ev.bond[:500], self.ev.day[:500], self.ev.prev_day[:500], self.ev.prev_price[:500])
        b = e2.value(self.ev.bond[:500], self.ev.day[:500], self.ev.prev_day[:500], self.ev.prev_price[:500])
        np.testing.assert_array_equal(a.price, b.price)
        for L in a.levels:
            np.testing.assert_array_equal(a.lo[L], b.lo[L])
            np.testing.assert_array_equal(a.hi[L], b.hi[L])

    def test_batch_equals_single_request(self):
        k = 60
        r = self.eng.value(self.ev.bond[:k], self.ev.day[:k], self.ev.prev_day[:k], self.ev.prev_price[:k])
        for i in range(k):
            pd_ = None if self.ev.prev_day[i] < 0 else int(self.ev.prev_day[i])
            pp = None if pd_ is None else float(self.ev.prev_price[i])
            one = self.eng.value_one(int(self.ev.bond[i]), int(self.ev.day[i]), pd_, pp)
            self.assertAlmostEqual(one["price"], r.price[i], places=10)
            for L in r.levels:
                self.assertAlmostEqual(one["intervals"][L][0], r.lo[L][i], places=10)
                self.assertAlmostEqual(one["intervals"][L][1], r.hi[L][i], places=10)


class TestNoLookAhead(EngineCase):
    def test_fitted_state_unchanged_when_post_split_data_is_destroyed(self):
        m = self.market
        S = m.split_day
        liquid_yield = m.liquid_yield.copy()
        liquid_yield[S:] *= 1.7  # wreck every post-split dealer mark
        tr = m.trades
        post = tr.day >= S
        price = np.where(post, tr.price * 0.5, tr.price)  # wreck every post-split print
        bad = dataclasses.replace(m, liquid_yield=liquid_yield, trades=TradeLog(tr.bond, tr.day, price))
        e2 = IlliquidValuationEngine().fit(bad)
        np.testing.assert_array_equal(self.eng.w, e2.w)
        np.testing.assert_array_equal(self.eng.v, e2.v)
        self.assertEqual((self.eng.beta0, self.eng.theta), (e2.beta0, e2.theta))
        np.testing.assert_array_equal(self.eng.calib_scores, e2.calib_scores)
        for L in (0.8, 0.9, 0.95):
            self.assertEqual(self.eng.conformal.quantile(L), e2.conformal.quantile(L))

    def test_calibration_uses_only_pre_split_labels(self):
        ev_all = print_events(self.market.trades)
        n_pre = int(np.sum(ev_all.day < self.market.split_day))
        self.assertLessEqual(self.eng.conformal.n_calibration, n_pre)


class TestBoundedInfluenceAndBadInputs(EngineCase):
    def _pick(self):
        i = int(np.nonzero(self.ev.prev_day >= 0)[0][0])
        return int(self.ev.bond[i]), int(self.ev.day[i]), int(self.ev.prev_day[i])

    def test_single_stale_print_has_bounded_influence(self):
        b, d, pd_ = self._pick()
        base = self.eng.components([b], [d])
        for shift in (-50.0, -8.0, 8.0, 50.0):  # absurd-but-attainable prints, in sigma units
            ms, sg = self.eng._model(np.array([b]), np.array([pd_]))
            p = self.eng.z_to_price([b], [pd_], ms + shift * sg)
            comp = self.eng.components([b], [d], [pd_], p)
            if comp.has_hist[0]:
                move = abs(comp.centre[0] - base.centre[0])
                self.assertLessEqual(move, base.sigma[0] * self.eng.beta0 * WINSOR + 1e-9)

    def test_corrupt_prints_are_ignored_not_propagated(self):
        b, d, pd_ = self._pick()
        clean = self.eng.value_one(b, d)
        for bad in (np.nan, -5.0, 0.0, 1e9, np.inf):
            r = self.eng.value_one(b, d, pd_, bad)
            self.assertFalse(r["used_last_print"])
            self.assertAlmostEqual(r["price"], clean["price"], places=10)
            self.assertTrue(all(np.isfinite(x) for pair in r["intervals"].values() for x in pair))

    def test_print_on_or_after_valuation_day_is_ignored(self):
        b, d, _ = self._pick()
        for pd_ in (d, d + 1):
            self.assertFalse(self.eng.value_one(b, d, pd_, 98.0)["used_last_print"])

    def test_cold_start_bond_gets_finite_calibrated_interval(self):
        never = np.setdiff1d(np.arange(len(self.market.table)), np.concatenate([self.market.liquid_idx, self.market.trades.bond]))
        b = int(never[0]) if len(never) else int(self.ev.bond[0])
        r = self.eng.value_one(b, self.market.n_days - 1)
        lo, hi = r["intervals"][0.95]
        self.assertTrue(0 < lo < r["price"] < hi)
        self.assertFalse(r["used_last_print"])

    def test_shrinkage_weight_nonincreasing_in_staleness(self):
        d = np.arange(0, 400)
        w = self.eng.shrink(d)
        self.assertTrue(np.all(np.diff(w) <= 1e-15))
        self.assertTrue(np.all((w >= 0) & (w <= 1)))

    def test_matured_bond_and_out_of_window_day_raise(self):
        b, d = int(self.ev.bond[0]), int(self.ev.day[0])
        with self.assertRaises(ValueError):
            self.eng.value_one(b, self.market.n_days + 5)
        with self.assertRaises(ValueError):
            self.eng.value_one(b, -1)
        md = self.eng.table.maturity_day.copy()
        md[b] = d  # bond matures exactly on the valuation day -> ttm == 0
        e2 = copy.copy(self.eng)
        e2.table = dataclasses.replace(self.eng.table, maturity_day=md)
        with self.assertRaises(ValueError):
            e2.value_one(b, d)

    def test_unfitted_engine_refuses_to_answer(self):
        with self.assertRaises(RuntimeError):
            IlliquidValuationEngine().value_one(0, 10)

    def test_reference_data_validation(self):
        t = self.market.table
        kw = {f.name: getattr(t, f.name) for f in dataclasses.fields(t)}
        for field, val in (("rating", np.full(len(t), 11.0)), ("sector", np.full(len(t), 9)),
                           ("freq", np.full(len(t), 3.0)), ("coupon", np.full(len(t), -0.1)),
                           ("log_size", np.full(len(t), np.nan))):
            bad = dict(kw)
            bad[field] = val
            with self.assertRaises(ValueError, msg=field):
                BondTable(**bad)

    def test_fuzz_random_requests_always_finite_and_ordered(self):
        rng = np.random.default_rng(0)
        n = 3000
        b = rng.integers(0, len(self.market.table), n)
        d = rng.integers(40, self.market.n_days, n)
        pd_ = np.where(rng.random(n) < 0.5, rng.integers(0, 40, n), -1)
        pp = np.where(pd_ >= 0, rng.uniform(40, 130, n), np.nan)  # includes junk prices
        r = self.eng.value(b, d, pd_, pp, levels=(0.8, 0.95))
        self.assertTrue(np.all(np.isfinite(r.price)))
        self.assertTrue(np.all(r.lo[0.95] <= r.lo[0.8] + 1e-12) and np.all(r.hi[0.8] <= r.hi[0.95] + 1e-12))


class TestRegimeShift(unittest.TestCase):
    def test_aci_restores_coverage_that_static_conformal_loses(self):
        mk, _ = generate_market(seed=5, n_bonds=1500, n_days=300, split_day=200, regime="crisis")
        eng = IlliquidValuationEngine().fit(mk)
        res = E.evaluate_regime_shift(eng, mk, gamma=0.01)["levels"]["0.9"]
        self.assertLess(res["coverage_static"], 0.85)               # shift really hurts the static method
        self.assertLessEqual(res["aci_abs_gap"], res["aci_bound"] + 1e-12)  # proven ACI bound holds
        self.assertAlmostEqual(res["coverage_aci"], 0.9, delta=0.02)


if __name__ == "__main__":
    unittest.main()
