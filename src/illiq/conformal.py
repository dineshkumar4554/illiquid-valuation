"""Distribution-free uncertainty: split-conformal (Mondrian) and adaptive conformal.

Score convention: s = |label - centre| / scale  (normalised absolute residual).
Interval for level L is centre +/- q * scale where q is the conformal quantile.

Finite-sample guarantee (Vovk; Lei et al. 2018): if calibration and test scores
are exchangeable within a group, P(s_test <= q_L) >= L with
q_L = the ceil((n+1) L)-th smallest calibration score (infinite if that index > n).
"""
from __future__ import annotations

import bisect
import math
from collections import deque

import numpy as np

INF = float("inf")


def conformal_quantile(sorted_scores: np.ndarray, level: float) -> float:
    """Finite-sample-corrected empirical quantile. `sorted_scores` ascending.

    level >= 1 -> +inf (trivial interval); level <= 0 -> -inf (empty interval).
    """
    n = len(sorted_scores)
    if level <= 0.0:
        return -INF
    if level >= 1.0 or n == 0:
        return INF
    k = math.ceil((n + 1) * level - 1e-12)
    if k > n:
        return INF
    if k < 1:
        return -INF
    return float(sorted_scores[k - 1])


class MondrianConformal:
    """Group-conditional split conformal with global fallback for tiny groups."""

    def __init__(self, min_group: int = 40):
        self.min_group = int(min_group)
        self._by_group: dict[int, np.ndarray] = {}
        self._global = np.empty(0)

    def fit(self, scores: np.ndarray, groups: np.ndarray) -> "MondrianConformal":
        scores = np.asarray(scores, dtype=np.float64)
        groups = np.asarray(groups)
        ok = np.isfinite(scores)
        scores, groups = scores[ok], groups[ok]
        self._global = np.sort(scores)
        self._by_group = {}
        for g in np.unique(groups):
            s = scores[groups == g]
            if len(s) >= self.min_group:
                self._by_group[int(g)] = np.sort(s)
        return self

    @property
    def n_calibration(self) -> int:
        return len(self._global)

    def quantile(self, level: float, group: int | None = None) -> float:
        """Conformal quantile for `group` at `level`.

        * unknown / tiny group           -> global quantile (pooled calibration).
        * group too small to resolve the level (ceil((n+1)L) > n) ->
              max(global quantile, group maximum): monotone in `level`, so intervals stay
              nested; the finite-sample guarantee is only heuristic in this corner.
        """
        if group is None or int(group) not in self._by_group:
            return conformal_quantile(self._global, level)
        arr = self._by_group[int(group)]
        q = conformal_quantile(arr, level)
        if math.isfinite(q) or level <= 0.0:
            return q
        return max(conformal_quantile(self._global, level), float(arr[-1]))

    def quantiles(self, level: float, groups: np.ndarray) -> np.ndarray:
        groups = np.asarray(groups)
        out = np.empty(len(groups))
        for g in np.unique(groups):
            out[groups == g] = self.quantile(level, int(g))
        return out

    def sorted_scores(self) -> np.ndarray:
        return self._global


class AdaptiveConformal:
    """Adaptive Conformal Inference (Gibbs & Candes 2021) with a rolling score pool.

    alpha_{t+1} = alpha_t + gamma * (alpha - err_t),  err_t = 1[s_t > q(alpha_t)].
    Long-run miss rate is within (max(alpha_1, 1 - alpha_1) + gamma) / (gamma * T)
    of alpha for ANY score sequence (adversarial shifts included), provided the
    intervals are nested in alpha - which `conformal_quantile` guarantees.
    """

    def __init__(self, calib_scores: np.ndarray, level: float, gamma: float = 0.01, window: int = 2000):
        if not 0.0 < level < 1.0:
            raise ValueError("level must be in (0, 1)")
        self.target_alpha = 1.0 - level
        self.alpha_t = self.target_alpha
        self.gamma = float(gamma)
        calib = [float(s) for s in np.sort(np.asarray(calib_scores, dtype=np.float64)) if np.isfinite(s)]
        self._queue = deque(calib[-window:] if len(calib) > window else calib)
        self._sorted = sorted(self._queue)
        self._window = int(window)

    def current_quantile(self) -> float:
        return conformal_quantile(np.asarray(self._sorted), 1.0 - self.alpha_t)

    def step(self, score: float) -> tuple[float, bool]:
        """Return (q_used, covered) for this score, then update state."""
        q = self.current_quantile()
        covered = bool(score <= q)
        err = 0.0 if covered else 1.0
        self.alpha_t += self.gamma * (self.target_alpha - err)
        if math.isfinite(score):
            self._queue.append(float(score))
            bisect.insort(self._sorted, float(score))
            if len(self._queue) > self._window:
                old = self._queue.popleft()
                del self._sorted[bisect.bisect_left(self._sorted, old)]
        return q, covered
