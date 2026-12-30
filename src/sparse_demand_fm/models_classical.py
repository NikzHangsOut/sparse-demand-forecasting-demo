"""Classical intermittent-demand baselines via statsforecast, plus NB quantiles for point methods."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

CLASSICAL_NAMES = ("Croston", "SBA", "TSB", "ADIDA", "IMAPA", "SeasonalNaive")


def _models(season: int):
    from statsforecast.models import ADIDA, IMAPA, TSB, CrostonClassic, CrostonSBA, SeasonalNaive

    return [
        CrostonClassic(alias="Croston"),
        CrostonSBA(alias="SBA"),
        TSB(alpha_d=0.1, alpha_p=0.1, alias="TSB"),
        ADIDA(alias="ADIDA"),
        IMAPA(alias="IMAPA"),
        SeasonalNaive(season_length=season, alias="SeasonalNaive"),
    ]


def histories(Y: np.ndarray, origin: int) -> list[np.ndarray]:
    """History of every series up to (excluding) the 1-based `origin` day, leading zeros removed."""
    o = origin - 1
    out = []
    for row in Y[:, :o]:
        start = int(np.argmax(row > 0)) if (row > 0).any() else 0
        out.append(row[start:].astype(np.float64))
    return out


def forecast_classical(hist: list[np.ndarray], h: int, season: int = 7, n_jobs: int = 1) -> dict[str, np.ndarray]:
    """Return {method: (n_series, h)} point forecasts for the six classical baselines."""
    from statsforecast import StatsForecast

    frames = []
    for i, y in enumerate(hist):
        frames.append(pd.DataFrame({"unique_id": i, "ds": np.arange(len(y)), "y": y}))
    df = pd.concat(frames, ignore_index=True)
    sf = StatsForecast(models=_models(season), freq=1, n_jobs=n_jobs)
    fc = sf.forecast(df=df, h=h)
    if "unique_id" not in fc.columns:
        fc = fc.reset_index()
    fc = fc.sort_values(["unique_id", "ds"])
    n = len(hist)
    out = {}
    for name in CLASSICAL_NAMES:
        out[name] = np.clip(fc[name].to_numpy().reshape(n, h), 0, None)
    return out


def dispersion_index(hist: list[np.ndarray], window: int = 365) -> np.ndarray:
    """Variance-to-mean ratio of the last `window` days of each history (floored at 1)."""
    d = np.ones(len(hist))
    for i, y in enumerate(hist):
        w = y[-window:]
        m = w.mean()
        if m > 0:
            d[i] = max(w.var() / m, 1.0)
    return d


def nb_quantiles(mean: np.ndarray, disp: np.ndarray, quantiles) -> np.ndarray:
    """Quantiles of a negative binomial with given mean and variance = disp * mean.

    Falls back to Poisson when disp is ~1. Returns array (n, h, n_quantiles).
    """
    mean = np.clip(np.asarray(mean, dtype=float), 0, None)
    n, h = mean.shape
    q = np.asarray(quantiles, dtype=float)
    out = np.zeros((n, h, q.size))
    d = np.broadcast_to(np.asarray(disp, dtype=float)[:, None], (n, h))
    pos = mean > 1e-9
    pois = pos & (d <= 1.0 + 1e-6)
    nb = pos & ~pois
    for k, qq in enumerate(q):
        if pois.any():
            out[..., k][pois] = stats.poisson.ppf(qq, mean[pois])
        if nb.any():
            p = 1.0 / d[nb]
            r = mean[nb] * p / (1.0 - p)
            out[..., k][nb] = stats.nbinom.ppf(qq, r, p)
    return out
