"""Synthetic corporate-bond market with a *known* ground truth.

Why synthetic: a valuation + uncertainty engine can only be certified when the
true value is known. The generator is deliberately NOT the engine's model:

  * truth contains terms the engine's linear feature map cannot represent
    (cubic rating term, sinusoidal tenor effect, heterogeneous market beta);
  * idiosyncratic shocks are heavy-tailed (Student-t, 5 dof) and heteroskedastic,
    so Gaussian intervals are mis-calibrated by construction;
  * non-liquid bonds sit in a different region of liquidity space than the
    liquid bonds the model is trained on (covariate shift);
  * regime="crisis" injects, after `split_day`, a volatility jump and a liquidity
    premium that the liquid universe does not reveal (concept shift).

Hidden state (`Truth`) is returned separately and is never read by the engine.
"""
from __future__ import annotations

import numpy as np

from .pricing import BenchmarkCurve, price_from_yield
from .types import DAYS_PER_YEAR, N_SECTORS, BondTable, Market, TradeLog, Truth

Z_MIN, Z_MAX = np.log(5.0), np.log(6000.0)  # 5 bp .. 6000 bp spread


def _student_t_unit(rng: np.random.Generator, size, dof: int = 5) -> np.ndarray:
    return rng.standard_t(dof, size=size) / np.sqrt(dof / (dof - 2.0))


def generate_market(
    seed: int = 7,
    n_bonds: int = 3000,
    n_days: int = 360,
    split_day: int = 240,
    regime: str = "calm",
    liquid_frac: float = 0.35,
    mid_frac: float = 0.35,
):
    if regime not in ("calm", "crisis"):
        raise ValueError("regime must be 'calm' or 'crisis'")
    if not (30 < split_day < n_days):
        raise ValueError("need 30 < split_day < n_days")
    rng = np.random.default_rng(seed)
    n = n_bonds

    # ---- static reference data ------------------------------------------------
    rating = rng.choice(np.arange(1, 11), size=n, p=[.03, .07, .12, .16, .17, .16, .12, .09, .05, .03]).astype(float)
    sector = rng.integers(0, N_SECTORS, n)
    secured = (rng.random(n) < 0.35).astype(float)
    log_volume = 2.0 - 0.10 * rating + rng.normal(0.0, 1.1, n)
    log_size = rng.normal(5.5, 0.7, n) + 0.05 * (10 - rating)
    coupon = np.round((0.07 + 0.006 * rating + rng.normal(0, 0.008, n)) / 0.00125) * 0.00125
    coupon = np.clip(coupon, 0.0, None)
    freq = rng.choice([1, 2, 4], size=n, p=[0.2, 0.6, 0.2]).astype(float)
    maturity_day = n_days + 180 + rng.integers(0, 365 * 10, n)  # >= ~0.5y left at the last day
    table = BondTable(coupon, freq, maturity_day.astype(float), rating, sector, secured, log_volume, log_size)

    order = np.argsort(-log_volume)
    n_liq, n_mid = int(liquid_frac * n), int(mid_frac * n)
    liquid_idx = np.sort(order[:n_liq])
    mid_idx = order[n_liq:n_liq + n_mid]
    illiq_idx = order[n_liq + n_mid:]
    nonliquid_idx = np.sort(np.concatenate([mid_idx, illiq_idx]))

    # ---- latent dynamics ---------------------------------------------------------
    ill_raw = -log_volume
    ill_s = (ill_raw - ill_raw.mean()) / ill_raw.std()
    sec_eff = rng.normal(0.0, 0.15, N_SECTORS)
    beta = np.clip(1.0 + 0.04 * (rating - 5) + 0.05 * ill_s, 0.5, 1.8)
    sig_i = 0.05 + 0.012 * rating + 0.025 * np.maximum(ill_s, 0.0)
    tau_i = 0.008 + 0.012 * np.maximum(ill_s, 0.0)  # print noise (log-spread units)

    eps_f = rng.normal(size=n_days)
    eps_l = rng.normal(size=n_days)
    eta = _student_t_unit(rng, (n_days, n))
    u0 = _student_t_unit(rng, n)
    mark_noise = rng.normal(0.0, 0.01, (n_days, len(liquid_idx)))
    trade_noise = rng.normal(size=(n_days, n))
    trade_u = rng.random((n_days, n))

    ramp = np.clip((np.arange(n_days) - split_day) / 20.0, 0.0, 1.0)
    crisis = regime == "crisis"
    vol_mult = np.where((np.arange(n_days) >= split_day) & crisis, 3.0, 1.0)

    F = np.zeros(n_days)
    for t in range(1, n_days):
        F[t] = 0.98 * F[t - 1] + 0.025 * vol_mult[t] * eps_f[t]
    if crisis:
        F = F + 0.30 * ramp
    shift = np.cumsum(0.0004 * eps_l)

    phi = 0.985
    u = np.zeros((n_days, n))
    u[0] = sig_i * u0
    sig_mult = np.where((np.arange(n_days) >= split_day) & crisis, 1.6, 1.0)
    for t in range(1, n_days):
        u[t] = phi * u[t - 1] + sig_i * sig_mult[t] * np.sqrt(1 - phi ** 2) * eta[t]

    z = np.empty((n_days, n))
    r = rating
    for t in range(n_days):
        ttm = np.maximum((maturity_day - t) / DAYS_PER_YEAR, 1e-3)
        lt = np.log1p(ttm)
        static = (
            np.log(35.0) + 0.26 * r + 0.011 * r ** 2 + 0.0012 * r ** 3
            + 0.30 * lt - 0.10 * np.sin(1.7 * lt)
            + sec_eff[sector] - 0.18 * secured
            + 0.22 * ill_s + 0.05 * ill_s ** 2 + 0.012 * (r - 5.5) * ill_s
        )
        crunch = 0.18 * ramp[t] * np.maximum(ill_s, 0.0) if crisis else 0.0
        z[t] = static + beta * F[t] + u[t] + crunch
    z = np.clip(z, Z_MIN, Z_MAX)

    curve = BenchmarkCurve(shift)

    # ---- observations the engine may see -------------------------------------------
    t_grid = np.arange(n_days)[:, None]
    ttm_liq = np.maximum((maturity_day[liquid_idx][None, :] - t_grid) / DAYS_PER_YEAR, 1e-3)
    rf_liq = np.interp(ttm_liq, BenchmarkCurve.TENORS, BenchmarkCurve.BASE) + shift[:, None]
    liquid_yield = rf_liq + np.exp(z[:, liquid_idx] + mark_noise) / 1e4

    p_trade = np.zeros(n)
    p_trade[mid_idx] = 0.05
    p_trade[illiq_idx] = 0.012
    traded = trade_u < p_trade[None, :]
    traded[:, liquid_idx] = False
    day_e, bond_e = np.nonzero(traded)  # sorted by (day, bond)
    ttm_e = np.maximum((maturity_day[bond_e] - day_e) / DAYS_PER_YEAR, 1e-3)
    z_obs = z[day_e, bond_e] + tau_i[bond_e] * trade_noise[day_e, bond_e]
    y_e = np.interp(ttm_e, BenchmarkCurve.TENORS, BenchmarkCurve.BASE) + shift[day_e] + np.exp(z_obs) / 1e4
    price_e = np.round(price_from_yield(y_e, ttm_e, coupon[bond_e], freq[bond_e]), 2)
    trades = TradeLog(bond_e.astype(np.int64), day_e.astype(np.int64), price_e)

    market = Market(table, curve, n_days, split_day, liquid_idx, liquid_yield, trades)
    truth = Truth(z, regime)
    return market, truth
