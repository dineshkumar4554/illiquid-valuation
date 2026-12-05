"""Deterministic fixed-income pricing primitives.

Conventions (documented, not implicit):
  * Time is measured in ACT/365F years: ttm = (maturity_day - day) / 365.
  * Prices are *clean* prices per 100 face; accrued uses linear accrual within the
    current coupon period.
  * Compounding frequency equals coupon frequency (street convention).
  * All functions are vectorised over bonds and contain no hidden state.
"""
from __future__ import annotations

import numpy as np

_EPS_T = 1e-9
YIELD_LO = -0.20
YIELD_HI = 2.00


def _as1d(x) -> np.ndarray:
    return np.atleast_1d(np.asarray(x, dtype=np.float64))


def _cashflow_grid(ttm: np.ndarray, freq: np.ndarray):
    """Return (times[N,K], mask[N,K]) of remaining cash-flow times, last at index 0."""
    kmax = int(np.ceil(np.max(ttm * freq))) + 1
    j = np.arange(kmax, dtype=np.float64)[None, :]
    t = ttm[:, None] - j / freq[:, None]
    return t, t > _EPS_T


def _prep(y, ttm, coupon, freq):
    y, ttm, coupon, freq = (np.array(a) for a in map(_as1d, np.broadcast_arrays(y, ttm, coupon, freq)))
    if np.any(ttm <= 0):
        raise ValueError("bond has matured: ttm must be > 0")
    if np.any(1.0 + y / freq <= 0):
        raise ValueError("yield too negative for compounding frequency")
    return y, ttm, coupon, freq


def price_from_yield(y, ttm, coupon, freq, clean: bool = True) -> np.ndarray:
    """Price per 100 face for yield `y` (decimal, compounded `freq` times a year).

    Closed form, O(N) regardless of maturity: the n remaining coupons fall at
    t_first + k/freq, k = 0..n-1, so with v = 1/(1 + y/freq)

        dirty = (c/freq*100) * v^(freq*t_first) * (1 - v^n)/(1 - v)  +  100 * v^(freq*ttm).

    `price_from_yield_reference` is the explicit cash-flow-grid implementation used as a
    test oracle; the two agree to ~1e-12.
    """
    y, ttm, coupon, freq = _prep(y, ttm, coupon, freq)
    v = 1.0 / (1.0 + y / freq)
    n = np.ceil((ttm - _EPS_T) * freq)
    t_first = ttm - (n - 1.0) / freq
    one_minus_v = 1.0 - v
    flat = np.abs(one_minus_v) < 1e-12
    series = np.where(flat, n, (1.0 - v ** n) / np.where(flat, 1.0, one_minus_v))
    cpn = coupon / freq * 100.0
    dirty = cpn * v ** (freq * t_first) * series + 100.0 * v ** (freq * ttm)
    if not clean:
        return dirty
    return dirty - coupon * 100.0 * (1.0 / freq - t_first)


def price_from_yield_reference(y, ttm, coupon, freq, clean: bool = True) -> np.ndarray:
    """Explicit cash-flow-grid pricer (slow, obviously-correct oracle for tests)."""
    y, ttm, coupon, freq = _prep(y, ttm, coupon, freq)
    t, mask = _cashflow_grid(ttm, freq)
    base = 1.0 + y / freq
    cpn = coupon / freq * 100.0
    disc = np.where(mask, base[:, None] ** (-freq[:, None] * np.where(mask, t, 0.0)), 0.0)
    dirty = (cpn[:, None] * disc).sum(axis=1) + 100.0 * base ** (-freq * ttm)
    if not clean:
        return dirty
    n_cf = mask.sum(axis=1)
    t_first = ttm - (n_cf - 1) / freq
    return dirty - coupon * 100.0 * (1.0 / freq - t_first)


def yield_from_price(price, ttm, coupon, freq, iters: int = 42) -> np.ndarray:
    """Invert clean price -> yield by vectorised bisection (price is strictly
    decreasing in yield). Returns NaN where the price is not attainable."""
    price, ttm, coupon, freq = (np.array(a) for a in map(_as1d, np.broadcast_arrays(price, ttm, coupon, freq)))
    lo = np.full_like(price, YIELD_LO)
    hi = np.full_like(price, YIELD_HI)
    p_lo = price_from_yield(lo, ttm, coupon, freq)
    p_hi = price_from_yield(hi, ttm, coupon, freq)
    ok = np.isfinite(price) & (price <= p_lo) & (price >= p_hi)
    price_safe = np.where(ok, price, p_hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        p_mid = price_from_yield(mid, ttm, coupon, freq)
        go_up = p_mid > price_safe  # price too high -> need a higher yield
        lo = np.where(go_up, mid, lo)
        hi = np.where(go_up, hi, mid)
    out = 0.5 * (lo + hi)
    return np.where(ok, out, np.nan)


def modified_duration(y, ttm, coupon, freq, bump: float = 1e-4) -> np.ndarray:
    """Modified duration via central difference (diagnostics only)."""
    y, ttm, coupon, freq = (np.array(a) for a in map(_as1d, np.broadcast_arrays(y, ttm, coupon, freq)))
    up = price_from_yield(y + bump, ttm, coupon, freq, clean=False)
    dn = price_from_yield(y - bump, ttm, coupon, freq, clean=False)
    mid = price_from_yield(y, ttm, coupon, freq, clean=False)
    return -(up - dn) / (2 * bump * mid)


class BenchmarkCurve:
    """Risk-free benchmark: fixed term-structure shape + daily parallel shift."""

    TENORS = np.array([0.25, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 30.0])
    BASE = np.array([0.0640, 0.0655, 0.0670, 0.0680, 0.0695, 0.0705, 0.0715, 0.0725, 0.0730])

    def __init__(self, shift: np.ndarray):
        self.shift = np.asarray(shift, dtype=np.float64)

    def yield_at(self, ttm, day) -> np.ndarray:
        ttm = _as1d(ttm)
        day = np.asarray(day).astype(np.int64)
        if np.any(day < 0) or np.any(day >= len(self.shift)):
            raise ValueError("benchmark curve unavailable for requested day")
        return np.interp(ttm, self.TENORS, self.BASE) + self.shift[day]
