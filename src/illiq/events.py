"""Turn a raw trade log into valuation events: (bond, day, label, previous print)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import TradeLog


@dataclass(frozen=True)
class Events:
    bond: np.ndarray
    day: np.ndarray
    price: np.ndarray        # observed print on `day` (the label)
    prev_day: np.ndarray     # -1 if the bond had no earlier print
    prev_price: np.ndarray   # NaN if none

    def __len__(self) -> int:
        return len(self.bond)

    def select(self, mask: np.ndarray) -> "Events":
        return Events(self.bond[mask], self.day[mask], self.price[mask], self.prev_day[mask], self.prev_price[mask])


def print_events(trades: TradeLog) -> Events:
    """One event per print; `prev_*` is the same bond's immediately preceding print on an
    earlier day. Result is ordered by (day, bond)."""
    order = np.lexsort((trades.day, trades.bond))
    b, d, p = trades.bond[order], trades.day[order], trades.price[order]
    same = np.zeros(len(b), dtype=bool)
    same[1:] = (b[1:] == b[:-1]) & (d[1:] > d[:-1])
    prev_day = np.where(same, np.roll(d, 1), -1)
    prev_price = np.where(same, np.roll(p, 1), np.nan)
    chrono = np.lexsort((b, d))
    return Events(b[chrono], d[chrono], p[chrono], prev_day[chrono], prev_price[chrono])
