"""Typed containers shared by the data generator, the engine and the evaluator."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_SECTORS = 5
DAYS_PER_YEAR = 365.0


@dataclass(frozen=True)
class BondTable:
    """Struct-of-arrays static reference data (one row per bond)."""

    coupon: np.ndarray       # decimal, e.g. 0.095
    freq: np.ndarray         # coupons per year (1, 2, 4)
    maturity_day: np.ndarray  # absolute day index of maturity
    rating: np.ndarray       # 1 (AAA) ... 10 (CCC)
    sector: np.ndarray       # 0 .. N_SECTORS-1
    secured: np.ndarray      # 0/1
    log_volume: np.ndarray   # log average daily traded volume (liquidity proxy)
    log_size: np.ndarray     # log issue size

    def __post_init__(self):
        n = len(self.coupon)
        for name in ("freq", "maturity_day", "rating", "sector", "secured", "log_volume", "log_size"):
            arr = getattr(self, name)
            if len(arr) != n:
                raise ValueError(f"BondTable column {name!r} has length {len(arr)} != {n}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"BondTable column {name!r} contains non-finite values")
        if not np.all(np.isfinite(self.coupon)) or np.any(self.coupon < 0):
            raise ValueError("coupon must be finite and >= 0")
        if not np.all(np.isin(self.freq, (1, 2, 4, 12))):
            raise ValueError("freq must be one of 1, 2, 4, 12")
        if np.any((self.rating < 1) | (self.rating > 10)):
            raise ValueError("rating must lie in [1, 10]")
        if np.any((self.sector < 0) | (self.sector >= N_SECTORS)):
            raise ValueError(f"sector must lie in [0, {N_SECTORS - 1}]")

    def __len__(self) -> int:
        return len(self.coupon)

    def ttm(self, idx, day) -> np.ndarray:
        """Years to maturity (ACT/365F) of bonds `idx` on `day` (scalar or array)."""
        idx = np.asarray(idx)
        return (self.maturity_day[idx] - np.asarray(day, dtype=np.float64)) / DAYS_PER_YEAR


@dataclass(frozen=True)
class TradeLog:
    """Observed prints of non-liquid bonds: clean prices, as reported by the venue."""

    bond: np.ndarray   # int bond index
    day: np.ndarray    # int day index
    price: np.ndarray  # clean price per 100 (rounded to the 0.01 tick)

    def __len__(self) -> int:
        return len(self.bond)


@dataclass(frozen=True)
class Market:
    """Everything the valuation engine is allowed to see."""

    table: BondTable
    curve: object            # BenchmarkCurve
    n_days: int
    split_day: int           # engine is fitted on data strictly before this day
    liquid_idx: np.ndarray   # bonds with daily dealer yield marks
    liquid_yield: np.ndarray  # (n_days, n_liquid) observed yields
    trades: TradeLog         # prints of the remaining (non-liquid) bonds


@dataclass(frozen=True)
class Truth:
    """Hidden ground truth. Only the evaluator may touch this."""

    z: np.ndarray            # (n_days, n_bonds) true log-spread (bps)
    regime: str
