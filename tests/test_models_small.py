import numpy as np
import pandas as pd

from sparse_demand_fm.config import LGBMConfig
from sparse_demand_fm.models_classical import forecast_classical
from sparse_demand_fm.models_lgbm import build_features
from sparse_demand_fm.selector import apply_map, fit_selector


def test_classical_forecasts_shape_and_nonnegative():
    rng = np.random.default_rng(0)
    hist = [rng.poisson(0.5, 120).astype(float) for _ in range(3)]
    out = forecast_classical(hist, h=7)
    assert set(out) == {"Croston", "SBA", "TSB", "ADIDA", "IMAPA", "SeasonalNaive"}
    for v in out.values():
        assert v.shape == (3, 7)
        assert (v >= 0).all()


def _toy(n_days=900):
    rng = np.random.default_rng(1)
    Y = rng.poisson(1.0, (2, n_days)).astype(np.float32)
    meta = pd.DataFrame(
        {
            "store_id": ["ZONE_A_1", "ZONE_B_1"],
            "dept_id": ["A", "B"],
            "cat_id": ["X", "X"],
            "state_id": ["ZONE_A", "ZONE_B"],
            "sb_class": ["smooth", "lumpy"],
        }
    )
    cal = pd.DataFrame(
        {
            "date": pd.date_range("2011-01-29", periods=n_days).astype(str),
            "wday": np.arange(n_days) % 7 + 1,
            "month": 1,
            "snap_ZONE_A": 0,
            "snap_ZONE_B": 1,
            "event_name_1": [None] * n_days,
        }
    )
    return Y, meta, cal


def test_lgbm_features_do_not_peek_into_future():
    Y, meta, cal = _toy()
    origin = 800
    days = np.arange(origin - 1, origin - 1 + 28)
    X1 = build_features(Y, meta, cal, days, origin, LGBMConfig())
    Y2 = Y.copy()
    Y2[:, origin - 1 :] = 999.0  # change everything from the origin on
    X2 = build_features(Y2, meta, cal, days, origin, LGBMConfig())
    pd.testing.assert_frame_equal(X1, X2)


def test_selector_uses_validation_only():
    rows = []
    for origin, best in [(1, "A"), (2, "B")]:
        for m in ["A", "B"]:
            rows.append({"origin": origin, "sb_class": "lumpy", "method": m, "spl": 0.1 if m == best else 0.5, "idx": 0})
    df = pd.DataFrame(rows)
    sel = fit_selector(df, [1], ["A", "B"])
    assert sel == {"lumpy": "A"}
    picked = apply_map(df, sel, "Sel")
    assert set(picked.method) == {"Sel"} and len(picked) == 2
