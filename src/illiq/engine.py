"""Valuation engine for non-actively-traded bonds: point estimate + calibrated interval.

Formulation (all in z = log spread-to-benchmark in bps):

    z_{i,t} = m_t + w' (phi(x_{i,t}) - phibar_t)  +  u_{i,t}                 (1) fundamental model
    m_t, phibar_t : same-day cross-sectional means over the LIQUID universe (market anchor)
    u_{i,t}       : bond-specific residual, scale sigma(x) (heteroskedastic), persistent (OU-like)

    A stale print z_p at day t-d carries information about u_{i,t} through shrinkage:

        s_p        = clip((z_p - model_p) / sigma_p, -C, C)                  (bounded influence)
        centre     = model_t + sigma_t * beta0 * exp(-d / theta) * s_p       (2) OU / Kalman form
        sigma_f    = sigma_t * sqrt(vr(d))                                   (staleness-dependent scale)

    beta0, theta, vr(.) are fitted by least squares on historical print pairs of non-liquid bonds.
    Uncertainty is then made *distribution-free* by Mondrian split-conformal calibration of
        s = |z_label - centre| / sigma_f
    on those same pairs. Price intervals follow from the monotone map z -> yield -> price, so
    coverage in z-space transfers exactly to price-space.

Leakage control: every fitted quantity uses only days < market.split_day.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conformal import MondrianConformal
from .events import print_events
from .features import FeatureSpec, build_features
from .pricing import price_from_yield, yield_from_price
from .types import Market

WINSOR = 4.0        # bounded influence of one stale print (in sigma units)
LABEL_CLIP = 6.0    # robustness clip used ONLY when fitting shrinkage parameters
MIN_SIGMA = 0.01
Z_FLOOR, Z_CEIL = 0.0, float(np.log(20000.0))  # 1 bp .. 20000 bp, price-map domain
N_LIQ_BINS = 3
RATING_EDGES = np.array([3.5, 6.5])
STALE_EDGES = np.array([10.0, 60.0])


@dataclass
class Components:
    """Intermediate quantities for a batch of valuation requests."""

    bond: np.ndarray
    day: np.ndarray
    model_z: np.ndarray    # fundamental-model log spread
    sigma: np.ndarray      # model-only scale sigma(x)
    centre: np.ndarray     # fused log-spread centre
    sigma_f: np.ndarray    # fused scale
    has_hist: np.ndarray   # bool: a valid previous print was used
    stale_days: np.ndarray
    group: np.ndarray      # Mondrian group id


@dataclass
class ValuationResult:
    price: np.ndarray
    yield_: np.ndarray
    spread_bps: np.ndarray
    levels: tuple
    lo: dict   # level -> price lower bound
    hi: dict   # level -> price upper bound
    unbounded: dict  # level -> bool mask (conformal quantile was infinite)
    components: Components


class IlliquidValuationEngine:
    def __init__(self, ridge: float = 1.0, min_group: int = 40, winsor: float = WINSOR):
        self.ridge = float(ridge)
        self.min_group = int(min_group)
        self.winsor = float(winsor)
        self.fitted = False

    # ------------------------------------------------------------------ helpers
    def _check(self):
        if not self.fitted:
            raise RuntimeError("engine is not fitted")

    def _check_days(self, day: np.ndarray):
        if np.any(day < 0) or np.any(day >= self.n_days):
            raise ValueError("as-of day outside the market-data window")

    def price_to_z(self, bond, day, price) -> np.ndarray:
        """Clean price -> log-spread (bps). NaN if the price is not attainable."""
        t = self.table
        bond, day = np.atleast_1d(bond).astype(int), np.atleast_1d(day).astype(int)
        price = np.atleast_1d(np.asarray(price, dtype=np.float64))
        ttm = t.ttm(bond, day)
        y = yield_from_price(price, ttm, t.coupon[bond], t.freq[bond])
        rf = self.curve.yield_at(ttm, day)
        spread = (y - rf) * 1e4
        return np.log(np.clip(spread, 1.0, None))  # NaN propagates

    def z_to_price(self, bond, day, z) -> np.ndarray:
        """Log-spread -> clean price via the benchmark curve (monotone decreasing in z)."""
        t = self.table
        bond, day = np.atleast_1d(bond).astype(int), np.atleast_1d(day).astype(int)
        ttm = t.ttm(bond, day)
        z = np.clip(np.asarray(z, dtype=np.float64), Z_FLOOR, Z_CEIL)
        y = self.curve.yield_at(ttm, day) + np.exp(z) / 1e4
        return price_from_yield(y, ttm, t.coupon[bond], t.freq[bond])

    def _features(self, bond, day):
        ttm = self.table.ttm(bond, day)
        return build_features(self.table, bond, ttm, self.spec)

    def _model(self, bond, day):
        f = self._features(bond, day)
        model_z = self.m[day] + (f - self.pbar[day]) @ self.w
        sigma = np.maximum(np.exp(self.v[0] + f @ self.v[1:]) * self.c0, MIN_SIGMA)
        return model_z, sigma

    def _group(self, bond, has_hist, stale_days) -> np.ndarray:
        """Mondrian cell = (history class) x (liquidity tercile) x (rating bucket)."""
        hc = np.where(has_hist, 1 + np.digitize(stale_days, STALE_EDGES), 0)     # 0 none, 1..3 by staleness
        lb = np.digitize(self.table.log_volume[bond], self.liq_edges)            # 0..2
        rb = np.digitize(self.table.rating[bond], RATING_EDGES)                  # 0..2 (IG / mid / HY)
        return (hc * N_LIQ_BINS + lb) * 3 + rb

    def shrink(self, d) -> np.ndarray:
        """beta(d): weight placed on the stale print's standardised residual."""
        d = np.asarray(d, dtype=np.float64)
        decay = np.ones_like(d) if np.isinf(self.theta) else np.exp(-d / self.theta)
        return self.beta0 * decay

    def var_ratio(self, d) -> np.ndarray:
        return np.interp(np.asarray(d, dtype=np.float64), self.vr_x, self.vr_y)

    # ------------------------------------------------------------ components
    def components(self, bond, day, prev_day=None, prev_price=None) -> Components:
        """Model + fusion quantities for requests (bond, day) with optional last print."""
        self._check()
        bond = np.atleast_1d(bond).astype(int)
        day = np.atleast_1d(day).astype(int)
        n = len(bond)
        self._check_days(day)
        if np.any(self.table.ttm(bond, day) <= 0):
            raise ValueError("bond has matured on the requested day")
        prev_day = np.full(n, -1) if prev_day is None else np.atleast_1d(prev_day).astype(int)
        prev_price = np.full(n, np.nan) if prev_price is None else np.atleast_1d(np.asarray(prev_price, dtype=np.float64))

        model_z, sigma = self._model(bond, day)
        valid = (prev_day >= 0) & (prev_day < day) & np.isfinite(prev_price)
        s_prev = np.zeros(n)
        idx = np.nonzero(valid)[0]
        if idx.size:
            zp = self.price_to_z(bond[idx], prev_day[idx], prev_price[idx])
            good = np.isfinite(zp)  # unattainable / corrupt prints are ignored, never propagated
            valid[idx[~good]] = False
            idx, zp = idx[good], zp[good]
            if idx.size:
                mp, sp = self._model(bond[idx], prev_day[idx])
                s_prev[idx] = np.clip((zp - mp) / sp, -self.winsor, self.winsor)
        d = np.where(valid, day - prev_day, 0).astype(np.float64)
        centre = model_z + np.where(valid, sigma * self.shrink(d) * s_prev, 0.0)
        sigma_f = sigma * np.where(valid, np.sqrt(self.var_ratio(d)), 1.0)
        return Components(bond, day, model_z, sigma, centre, sigma_f, valid, d, self._group(bond, valid, d))

    # ------------------------------------------------------------------ fit
    def fit(self, market: Market) -> "IlliquidValuationEngine":
        t, S = market.table, market.split_day
        self.table, self.curve, self.n_days, self.split_day = t, market.curve, market.n_days, S
        liq = np.asarray(market.liquid_idx)
        T = market.n_days
        days = np.arange(T)
        nl = len(liq)

        # --- liquid panel -> z marks and features --------------------------------
        ttm = (t.maturity_day[liq][None, :] - days[:, None]) / 365.0
        if np.any(ttm <= 0):
            raise ValueError("liquid universe contains matured bonds")
        rf = self.curve.yield_at(ttm.ravel(), np.repeat(days, nl)).reshape(T, nl)
        z = np.log(np.clip((market.liquid_yield - rf) * 1e4, 1.0, None))
        self.spec = FeatureSpec.fit(t, liq)
        feats = np.stack([build_features(t, liq, ttm[d], self.spec) for d in range(T)])  # (T, nl, d)
        d_feat = feats.shape[2]
        self.m = z.mean(axis=1)                 # market anchor (T,)
        self.pbar = feats.mean(axis=1)          # feature anchor (T, d)

        # --- (1) fundamental model: ridge on day-demeaned panel, days < split ---------
        X = (feats[:S] - self.pbar[:S, None, :]).reshape(-1, d_feat)
        y = (z[:S] - self.m[:S, None]).ravel()
        self.w = np.linalg.solve(X.T @ X + self.ridge * np.eye(d_feat), X.T @ y)
        res = y - X @ self.w

        # --- heteroskedastic scale model: log|res| ~ phi, then rescale to unit RMS -------
        Fr = np.column_stack([np.ones(len(res)), feats[:S].reshape(-1, d_feat)])
        self.v = np.linalg.solve(Fr.T @ Fr + 1e-3 * np.eye(d_feat + 1), Fr.T @ np.log(np.abs(res) + 1e-3))
        sig_raw = np.exp(Fr @ self.v)
        self.c0 = float(np.sqrt(np.mean((res / sig_raw) ** 2)))

        # --- liquidity bins (Mondrian) from the non-liquid universe ---------------------
        nonliq = np.setdiff1d(np.arange(len(t)), liq)
        self.liq_edges = np.quantile(t.log_volume[nonliq], [1 / 3, 2 / 3])

        # --- calibration events: consecutive prints of the same bond, label day < split ---
        ev = print_events(market.trades)
        ev = ev.select(ev.day < S)
        b, dday, pr, prev_day, prev_price = ev.bond, ev.day, ev.price, ev.prev_day, ev.prev_price
        z_label = self.price_to_z(b, dday, pr)
        ok = np.isfinite(z_label)
        b, dday, z_label, prev_day, prev_price = b[ok], dday[ok], z_label[ok], prev_day[ok], prev_price[ok]

        # temporary neutral fusion params so `components` can run for calibration
        self.beta0, self.theta = 0.0, np.inf
        self.vr_x, self.vr_y = np.array([0.0, 1.0]), np.array([1.0, 1.0])
        self.fitted = True
        comp = self.components(b, dday, prev_day, prev_price)

        # --- (2) fit shrinkage beta0, theta and staleness variance ratio -----------------
        s_next = np.clip((z_label - comp.model_z) / comp.sigma, -LABEL_CLIP, LABEL_CLIP)
        h = comp.has_hist
        # recover standardised previous residual (centre = model + sigma*0*s) -> recompute directly
        s_prev_all = self._standardised_prev(comp, prev_day, prev_price)
        dd, sp, sn = comp.stale_days[h], s_prev_all[h], s_next[h]
        best = (np.inf, 0.0, np.inf)
        for th in np.concatenate([np.geomspace(3.0, 600.0, 40), [np.inf]]):
            xx = sp * (np.ones_like(dd) if np.isinf(th) else np.exp(-dd / th))
            den = float(xx @ xx)
            b0 = float(np.clip((xx @ sn) / den, 0.0, 1.0)) if den > 0 else 0.0
            sse = float(((sn - b0 * xx) ** 2).sum())
            if sse < best[0]:
                best = (sse, b0, th)
        _, self.beta0, self.theta = best
        resid = sn - self.shrink(dd) * sp
        edges = np.quantile(dd, np.linspace(0, 1, 6))
        bins = np.clip(np.digitize(dd, edges[1:-1]), 0, 4)
        xs, ys = [], []
        for k in range(5):
            sel = bins == k
            if sel.sum() >= 20:
                xs.append(float(np.median(dd[sel])))
                ys.append(float(max(np.mean(resid[sel] ** 2), 0.25)))
        self.vr_x, self.vr_y = np.array(xs), np.array(ys)
        # make the ratio relative to the no-history scale of 1.0 at the model-only level
        # (conformal calibration absorbs any residual scale mismatch)

        # --- (3) conformal calibration of the full pipeline --------------------------------
        comp = self.components(b, dday, prev_day, prev_price)
        scores = np.abs(z_label - comp.centre) / comp.sigma_f
        self.conformal = MondrianConformal(self.min_group).fit(scores, comp.group)
        self.calib_scores, self.calib_groups = scores, comp.group
        return self

    def _standardised_prev(self, comp: Components, prev_day, prev_price) -> np.ndarray:
        """Winsorised standardised residual of the previous print for events with history."""
        out = np.zeros(len(comp.bond))
        idx = np.nonzero(comp.has_hist)[0]
        if idx.size:
            zp = self.price_to_z(comp.bond[idx], prev_day[idx], prev_price[idx])
            mp, sp = self._model(comp.bond[idx], prev_day[idx])
            out[idx] = np.clip((zp - mp) / sp, -self.winsor, self.winsor)
        return out

    # ------------------------------------------------------------------ public API
    def value(self, bond, day, prev_day=None, prev_price=None, levels=(0.8, 0.9, 0.95)) -> ValuationResult:
        """Point price and conformal price intervals for each (bond, day) request."""
        self._check()
        comp = self.components(bond, day, prev_day, prev_price)
        price = self.z_to_price(comp.bond, comp.day, comp.centre)
        spread = np.exp(np.clip(comp.centre, Z_FLOOR, Z_CEIL))
        y = self.curve.yield_at(self.table.ttm(comp.bond, comp.day), comp.day) + spread / 1e4
        lo, hi, unb = {}, {}, {}
        for L in levels:
            q = self.conformal.quantiles(L, comp.group)
            unb[L] = ~np.isfinite(q)
            qq = np.where(np.isfinite(q), q, 1e6)
            z_lo, z_hi = comp.centre - qq * comp.sigma_f, comp.centre + qq * comp.sigma_f
            lo[L] = self.z_to_price(comp.bond, comp.day, z_hi)   # wider spread -> lower price
            hi[L] = self.z_to_price(comp.bond, comp.day, z_lo)
        return ValuationResult(price, y, spread, tuple(levels), lo, hi, unb, comp)

    def value_one(self, bond: int, day: int, prev_day: int | None = None, prev_price: float | None = None,
                  levels=(0.8, 0.9, 0.95)) -> dict:
        """Convenience wrapper for a single request; returns plain Python floats."""
        r = self.value(
            [bond], [day],
            None if prev_day is None else [prev_day],
            None if prev_price is None else [prev_price],
            levels,
        )
        return {
            "price": float(r.price[0]), "yield": float(r.yield_[0]), "spread_bps": float(r.spread_bps[0]),
            "intervals": {L: (float(r.lo[L][0]), float(r.hi[L][0])) for L in levels},
            "used_last_print": bool(r.components.has_hist[0]),
            "stale_days": float(r.components.stale_days[0]),
        }
