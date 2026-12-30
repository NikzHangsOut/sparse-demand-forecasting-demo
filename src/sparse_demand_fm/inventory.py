"""Order-up-to inventory simulation driven by forecast quantiles.

Policy: periodic review every day, zero lead time. At the start of day t the
stock is raised to S_t (the forecast quantile at the target service level for
that day) unless the carried-over stock already exceeds S_t. Unmet demand is
lost. Stock left at the end of the day is carried and counts as holding.
"""

from __future__ import annotations

import numpy as np


def simulate(demand: np.ndarray, levels: np.ndarray) -> dict[str, np.ndarray]:
    """Vectorised over series. demand, levels: (n, h). Returns per-series totals."""
    demand = np.asarray(demand, dtype=float)
    levels = np.asarray(levels, dtype=float)
    n, h = demand.shape
    carry = np.zeros(n)
    served = np.zeros(n)
    stock_end = np.zeros(n)
    stockout_days = np.zeros(n)
    for t in range(h):
        on_hand = np.maximum(carry, levels[:, t])
        sold = np.minimum(on_hand, demand[:, t])
        served += sold
        stockout_days += (demand[:, t] > on_hand).astype(float)
        carry = on_hand - sold
        stock_end += carry
    return {
        "served": served,
        "demand": demand.sum(axis=1),
        "avg_stock": stock_end / h,
        "stockout_days": stockout_days,
    }
