"""Feature map for the fundamental (cross-sectional) spread model.

The model is linear in these features and is fitted on day-demeaned data, so no
constant is needed. Standardisation constants are fitted once on the liquid
universe and frozen in `FeatureSpec` (no data-dependent behaviour at inference).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import N_SECTORS, BondTable

FEATURE_NAMES = (
    ["rating", "rating^2", "log1p_ttm", "log1p_ttm^2", "rating*log1p_ttm"]
    + [f"sector_{k}" for k in range(1, N_SECTORS)]
    + ["secured", "illiq", "illiq^2", "rating*illiq", "size"]
)
N_FEATURES = len(FEATURE_NAMES)


@dataclass(frozen=True)
class FeatureSpec:
    illiq_mu: float
    illiq_sd: float
    size_mu: float
    size_sd: float

    @staticmethod
    def fit(table: BondTable, idx: np.ndarray) -> "FeatureSpec":
        ill = -table.log_volume[idx]
        return FeatureSpec(
            illiq_mu=float(ill.mean()),
            illiq_sd=float(ill.std() + 1e-12),
            size_mu=float(table.log_size[idx].mean()),
            size_sd=float(table.log_size[idx].std() + 1e-12),
        )


def build_features(table: BondTable, idx: np.ndarray, ttm: np.ndarray, spec: FeatureSpec) -> np.ndarray:
    """Return the (n, N_FEATURES) design matrix for bonds `idx` at times-to-maturity `ttm`."""
    idx = np.asarray(idx)
    ttm = np.asarray(ttm, dtype=np.float64)
    if np.any(ttm <= 0):
        raise ValueError("cannot value a matured bond (ttm <= 0)")
    r = (table.rating[idx] - 5.5) / 3.0
    lt = np.log1p(ttm)
    ill = (-table.log_volume[idx] - spec.illiq_mu) / spec.illiq_sd
    size = (table.log_size[idx] - spec.size_mu) / spec.size_sd
    sec = table.sector[idx].astype(int)
    cols = [r, r * r, lt, lt * lt, r * lt]
    cols += [(sec == k).astype(np.float64) for k in range(1, N_SECTORS)]
    cols += [table.secured[idx].astype(np.float64), ill, ill * ill, r * ill, size]
    return np.column_stack(cols)
