"""Held-out evaluation: accuracy, calibration, conditional coverage, regime shift, speed."""
from __future__ import annotations

import os
import platform
import time
from statistics import NormalDist

import numpy as np

from .conformal import AdaptiveConformal
from .engine import IlliquidValuationEngine
from .events import Events, print_events
from .types import Market, Truth

LEVELS = (0.8, 0.9, 0.95)
CURVE_LEVELS = tuple(np.round(np.linspace(0.05, 0.99, 20), 3))
HALF_TICK = 0.005  # observed prices are rounded to 0.01
MIN_BUCKET = 100   # buckets smaller than this are too noisy to judge (binomial SE > 3%)


def holdout_events(market: Market) -> Events:
    ev = print_events(market.trades)
    return ev.select(ev.day >= market.split_day)


def interval_score(lo, hi, x, alpha) -> np.ndarray:
    """Winkler/interval score (lower is better): width + penalty for misses."""
    return (hi - lo) + (2.0 / alpha) * (lo - x) * (x < lo) + (2.0 / alpha) * (x - hi) * (x > hi)


def _price_interval(engine, comp, q) -> tuple[np.ndarray, np.ndarray]:
    qq = np.where(np.isfinite(q), q, 1e6)
    z_lo, z_hi = comp.centre - qq * comp.sigma_f, comp.centre + qq * comp.sigma_f
    return engine.z_to_price(comp.bond, comp.day, z_hi), engine.z_to_price(comp.bond, comp.day, z_lo)


def _interval_methods(engine: IlliquidValuationEngine, comp, level: float) -> dict:
    """price-space (lo, hi) for each interval construction at a nominal level."""
    zq = NormalDist().inv_cdf(0.5 + level / 2.0)
    out = {}
    # Baseline A: model-only Gaussian (what a naive regression gives you)
    zl, zh = comp.model_z - zq * comp.sigma, comp.model_z + zq * comp.sigma
    out["gaussian_model_only"] = (engine.z_to_price(comp.bond, comp.day, zh), engine.z_to_price(comp.bond, comp.day, zl))
    # Baseline B: fused centre/scale, still Gaussian
    zl, zh = comp.centre - zq * comp.sigma_f, comp.centre + zq * comp.sigma_f
    out["gaussian_fused"] = (engine.z_to_price(comp.bond, comp.day, zh), engine.z_to_price(comp.bond, comp.day, zl))
    # Global split-conformal and Mondrian split-conformal
    out["conformal_global"] = _price_interval(engine, comp, np.full(len(comp.bond), engine.conformal.quantile(level, None)))
    out["conformal_mondrian"] = _price_interval(engine, comp, engine.conformal.quantiles(level, comp.group))
    return out


def evaluate_calm(engine: IlliquidValuationEngine, market: Market, truth: Truth) -> dict:
    ev = holdout_events(market)
    comp = engine.components(ev.bond, ev.day, ev.prev_day, ev.prev_price)
    z_true = truth.z[ev.day, ev.bond]
    p_true = engine.z_to_price(ev.bond, ev.day, z_true)
    p_obs = ev.price
    res: dict = {"n_events": int(len(ev)), "share_with_history": float(comp.has_hist.mean())}

    # ---- point accuracy (price units, vs hidden true price) ----------------------------
    p_model = engine.z_to_price(ev.bond, ev.day, comp.model_z)
    p_fused = engine.z_to_price(ev.bond, ev.day, comp.centre)
    z_prev = engine.price_to_z(ev.bond[comp.has_hist], ev.prev_day[comp.has_hist], ev.prev_price[comp.has_hist])
    z_carry = comp.model_z.copy()
    z_carry[comp.has_hist] = z_prev  # carry the last print's spread forward (re-priced today)
    p_carry = engine.z_to_price(ev.bond, ev.day, z_carry)
    res["mae_vs_true_price"] = {
        "carry_last_spread": float(np.mean(np.abs(p_carry - p_true))),
        "model_only": float(np.mean(np.abs(p_model - p_true))),
        "fused (ours)": float(np.mean(np.abs(p_fused - p_true))),
    }

    # ---- interval quality ----------------------------------------------------------------
    res["intervals"] = {}
    for L in LEVELS:
        alpha = 1.0 - L
        block = {}
        for name, (lo, hi) in _interval_methods(engine, comp, L).items():
            block[name] = {
                "coverage_vs_print": float(np.mean((p_obs >= lo - HALF_TICK) & (p_obs <= hi + HALF_TICK))),
                "coverage_vs_truth": float(np.mean((p_true >= lo) & (p_true <= hi))),
                "mean_width": float(np.mean(hi - lo)),
                "interval_score": float(np.mean(interval_score(lo, hi, p_obs, alpha))),
            }
        res["intervals"][str(L)] = block

    # ---- calibration curve (z-space score <= q is identical to price-space coverage) ----
    z_label = engine.price_to_z(ev.bond, ev.day, p_obs)
    score = np.abs(z_label - comp.centre) / comp.sigma_f
    cov_curve = [float(np.mean(score <= engine.conformal.quantiles(L, comp.group))) for L in CURVE_LEVELS]
    zq = [NormalDist().inv_cdf(0.5 + L / 2.0) for L in CURVE_LEVELS]
    cov_gauss = [float(np.mean(np.abs(z_label - comp.model_z) / comp.sigma <= k)) for k in zq]
    res["calibration_curve"] = {
        "levels": [float(l) for l in CURVE_LEVELS],
        "conformal_mondrian": cov_curve,
        "gaussian_model_only": cov_gauss,
        "ece_conformal": float(np.mean(np.abs(np.array(cov_curve) - np.array(CURVE_LEVELS)))),
        "ece_gaussian": float(np.mean(np.abs(np.array(cov_gauss) - np.array(CURVE_LEVELS)))),
    }

    # ---- conditional coverage at 90% (the part marginal coverage hides) --------------------
    L = 0.9
    ints = _interval_methods(engine, comp, L)
    rating = market.table.rating[ev.bond]
    stale = comp.stale_days
    buckets = {
        "rating IG(1-3)": rating <= 3,
        "rating mid(4-6)": (rating > 3) & (rating <= 6),
        "rating HY(7-10)": rating > 6,
        "no prior print": ~comp.has_hist,
        "stale<=10d": comp.has_hist & (stale <= 10),
        "stale 10-60d": comp.has_hist & (stale > 10) & (stale <= 60),
        "stale>60d": comp.has_hist & (stale > 60),
    }
    cond, counts = {}, {}
    for name, (lo, hi) in ints.items():
        hit = (p_obs >= lo - HALF_TICK) & (p_obs <= hi + HALF_TICK)
        counts[name] = {b: (int(hit[m].sum()), int(m.sum())) for b, m in buckets.items()}
        cond[name] = {b: (float(hit[m].mean()) if m.sum() >= MIN_BUCKET else None) for b, m in buckets.items()}
        vals = [v for v in cond[name].values() if v is not None]
        cond[name]["worst_abs_gap"] = float(max(abs(v - L) for v in vals))
    cond["bucket_sizes"] = {b: int(m.sum()) for b, m in buckets.items()}
    res["conditional_coverage_90"] = cond
    res["conditional_hits_n_90"] = counts  # (hits, n) per bucket, for pooling across seeds
    return res


def evaluate_regime_shift(engine: IlliquidValuationEngine, market: Market, gamma: float = 0.01) -> dict:
    """Crisis stress: static Mondrian conformal vs Adaptive Conformal Inference (ACI)."""
    ev = holdout_events(market)
    comp = engine.components(ev.bond, ev.day, ev.prev_day, ev.prev_price)
    z_label = engine.price_to_z(ev.bond, ev.day, ev.price)
    score = np.abs(z_label - comp.centre) / comp.sigma_f
    ok = np.isfinite(score)
    score, comp_day, grp = score[ok], ev.day[ok], comp.group[ok]
    pool = engine.conformal.sorted_scores()
    out = {"n_events": int(ok.sum()), "levels": {}}
    blocks = (comp_day - market.split_day) // 20
    for L in LEVELS:
        q_static = engine.conformal.quantiles(L, grp)
        cov_static = score <= q_static
        aci = AdaptiveConformal(pool, L, gamma=gamma)
        cov_aci = np.empty(len(score), dtype=bool)
        q_used = np.empty(len(score))
        for i, s in enumerate(score):
            q_used[i], cov_aci[i] = aci.step(float(s))
        finite = np.isfinite(q_used)
        out["levels"][str(L)] = {
            "coverage_static": float(cov_static.mean()),
            "coverage_aci": float(cov_aci.mean()),
            "aci_bound": float((max(1 - L, L) + gamma) / (gamma * len(score))),
            "aci_abs_gap": float(abs(cov_aci.mean() - L)),
            "median_q_static": float(np.median(q_static[np.isfinite(q_static)])),
            "median_q_aci": float(np.median(q_used[finite])) if finite.any() else None,
            "share_aci_unbounded": float(1.0 - finite.mean()),
            "coverage_by_20d_block_static": [float(cov_static[blocks == b].mean()) for b in np.unique(blocks)],
            "coverage_by_20d_block_aci": [float(cov_aci[blocks == b].mean()) for b in np.unique(blocks)],
        }
    return out


def benchmark_performance(engine: IlliquidValuationEngine, market: Market, n_batch: int = 100_000,
                          n_single: int = 2000) -> dict:
    ev = holdout_events(market)
    reps = int(np.ceil(n_batch / len(ev)))
    idx = np.tile(np.arange(len(ev)), reps)[:n_batch]
    chunks = [idx[i:i + 20_000] for i in range(0, n_batch, 20_000)]
    t0 = time.perf_counter()
    for c in chunks:
        engine.value(ev.bond[c], ev.day[c], ev.prev_day[c], ev.prev_price[c])
    dt = time.perf_counter() - t0
    lat = []
    for i in range(n_single):
        k = i % len(ev)
        t1 = time.perf_counter()
        engine.value_one(int(ev.bond[k]), int(ev.day[k]),
                         None if ev.prev_day[k] < 0 else int(ev.prev_day[k]),
                         None if ev.prev_day[k] < 0 else float(ev.prev_price[k]))
        lat.append((time.perf_counter() - t1) * 1e3)
    lat = np.array(lat)
    return {
        "batch_valuations_per_sec": float(n_batch / dt),
        "batch_size": n_batch,
        "single_latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                              "p99": float(np.percentile(lat, 99))},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "platform": platform.platform(), "cpus": os.cpu_count()},
    }
