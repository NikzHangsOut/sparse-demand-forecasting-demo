"""Scaled point and probabilistic error measures (M5-style scaling by in-sample naive-1 errors)."""

from __future__ import annotations

import numpy as np


def scales(hist: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Per-series (MAE scale, MSE scale) of the one-step naive forecast on the history."""
    s1 = np.empty(len(hist))
    s2 = np.empty(len(hist))
    for i, y in enumerate(hist):
        d = np.diff(y)
        s1[i] = np.abs(d).mean() if d.size else np.nan
        s2[i] = (d**2).mean() if d.size else np.nan
    return s1, s2


def mase(y: np.ndarray, f: np.ndarray, s1: np.ndarray) -> np.ndarray:
    return np.abs(y - f).mean(axis=1) / s1


def rmsse(y: np.ndarray, f: np.ndarray, s2: np.ndarray) -> np.ndarray:
    return np.sqrt(((y - f) ** 2).mean(axis=1) / s2)


def pinball(y: np.ndarray, q: np.ndarray, levels) -> np.ndarray:
    """Pinball loss averaged over horizon and quantile levels. y: (n,h), q: (n,h,k) -> (n,)."""
    tau = np.asarray(levels, dtype=float)[None, None, :]
    diff = y[..., None] - q
    loss = np.maximum(tau * diff, (tau - 1.0) * diff)
    return loss.mean(axis=(1, 2))


def spl(y: np.ndarray, q: np.ndarray, levels, s1: np.ndarray) -> np.ndarray:
    """Scaled pinball loss: pinball / MAE scale (as in the M5 Uncertainty competition)."""
    return pinball(y, q, levels) / s1


def coverage(y: np.ndarray, q: np.ndarray, levels, lo: float = 0.1, hi: float = 0.9) -> np.ndarray:
    """Share of horizon points inside the [lo, hi] quantile band (inclusive, which matters for zeros)."""
    levels = list(levels)
    ql, qh = q[..., levels.index(lo)], q[..., levels.index(hi)]
    return ((y >= ql) & (y <= qh)).mean(axis=1)
