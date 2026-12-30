"""End-to-end synthetic forecast evaluation; no dataset or pretrained weights required."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import metrics as M
from .classify import classify_matrix
from .config import HORIZON, QUANTILES, SB_CLASSES, SEASON, LGBMConfig
from .inventory import simulate
from .models_classical import dispersion_index, forecast_classical, histories, nb_quantiles
from .models_lgbm import forecast_lgbm
from .selector import apply_map, fit_selector


def synthetic_fixture(seed: int = 42):
    """Generate four artificial demand patterns, with no real observations or identifiers."""
    rng = np.random.default_rng(seed)
    n_days = 900
    series, labels = [], []
    for label in SB_CLASSES:
        for _ in range(2):
            if label == "smooth":
                demand = 1 + rng.poisson(7, n_days)
            elif label == "erratic":
                demand = np.where(rng.random(n_days) < .35, 22, 1)
            elif label == "intermittent":
                demand = (rng.random(n_days) < .25) * rng.integers(4, 7, n_days)
            else:
                demand = (rng.random(n_days) < .22) * np.where(rng.random(n_days) < .35, 22, 1)
            series.append(demand)
            labels.append(label)
    Y = np.asarray(series, dtype=np.float32)
    _, _, assigned = classify_matrix(Y[:, 760 - 365 - 1 : 760 - 1])
    if list(assigned) != labels:
        raise RuntimeError("Synthetic patterns did not cover the intended demand classes")
    meta = pd.DataFrame({
        "id": [f"SYNTH-{i:02d}" for i in range(len(Y))],
        "store_id": [f"STORE-{i % 2}" for i in range(len(Y))],
        "dept_id": ["DEPT-0"] * len(Y),
        "cat_id": ["CAT-0"] * len(Y),
        "state_id": ["ZONE_A" if i % 2 == 0 else "ZONE_B" for i in range(len(Y))],
        "sb_class": assigned,
    })
    dates = pd.date_range("2020-01-01", periods=n_days)
    cal = pd.DataFrame({
        "date": dates.astype(str),
        "wday": dates.dayofweek + 1,
        "month": dates.month,
        "snap_ZONE_A": 0,
        "snap_ZONE_B": 1,
        "event_name_1": [None] * n_days,
    })
    return Y, meta, cal


def evaluate_synthetic_origin(Y, meta, cal, origin: int) -> pd.DataFrame:
    """Evaluate point and probabilistic forecast baselines at one held-out forecast origin."""
    o = origin - 1
    hist = histories(Y, origin)
    actual = Y[:, o : o + HORIZON].astype(float)
    s1, s2 = M.scales(hist)
    if np.any(s1 <= 0) or np.any(s2 <= 0):
        raise ValueError("Scaled metrics require non-constant history")
    disp = dispersion_index(hist)
    preds = forecast_classical(hist, HORIZON, SEASON)
    cfg = LGBMConfig(train_days=120, num_boost_round=12)
    cfg.params.update({"min_data_in_leaf": 5, "num_threads": 1, "verbosity": -1})
    preds["LightGBM"] = forecast_lgbm(Y, meta, cal, origin, cfg)
    records = []
    for name, point in preds.items():
        quantiles = nb_quantiles(point, disp, QUANTILES)
        stock = simulate(actual, quantiles[..., QUANTILES.index(.9)])
        fill = np.divide(
            stock["served"], stock["demand"],
            out=np.full_like(stock["served"], np.nan), where=stock["demand"] > 0,
        )
        records.append(pd.DataFrame({
            "origin": origin,
            "idx": np.arange(len(Y)),
            "sb_class": meta["sb_class"].to_numpy(),
            "method": name,
            "mase": M.mase(actual, point, s1),
            "rmsse": M.rmsse(actual, point, s2),
            "spl": M.spl(actual, quantiles, QUANTILES, s1),
            "cov80": M.coverage(actual, quantiles, QUANTILES),
            "fill_rate_q90": fill,
            "avg_stock_q90": stock["avg_stock"],
        }))
    return pd.concat(records, ignore_index=True)


def run_demo() -> tuple[pd.DataFrame, dict[str, str]]:
    Y, meta, cal = synthetic_fixture()
    validation, test = 760, 820
    train_results = evaluate_synthetic_origin(Y, meta, cal, validation)
    test_results = evaluate_synthetic_origin(Y, meta, cal, test)
    candidates = train_results["method"].unique()
    selected = fit_selector(train_results, [validation], candidates, criterion="spl")
    result = pd.concat([test_results, apply_map(test_results, selected, "Class-Selected")], ignore_index=True)
    summary = result.groupby("method")[["mase", "rmsse", "spl", "cov80", "fill_rate_q90", "avg_stock_q90"]].mean()
    return summary, selected


def main():
    summary, selected = run_demo()
    print("SYNTHETIC DEMONSTRATION ONLY — no real benchmark or foundation model inference")
    print("Validation-selected methods:", selected)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
