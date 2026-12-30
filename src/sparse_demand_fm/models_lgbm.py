"""Global LightGBM model with lag features (lags >= horizon, so one model covers all 28 days)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import HORIZON, SB_CLASSES, LGBMConfig


def _rolling_mean(cs: np.ndarray, end: np.ndarray, w: int) -> np.ndarray:
    """Mean of Y[i, end-w+1 .. end] using a cumulative-sum matrix with a leading zero column."""
    return (cs[:, end + 1] - cs[:, end + 1 - w]) / w


def build_features(Y: np.ndarray, meta: pd.DataFrame, cal: pd.DataFrame, days: np.ndarray, origin: int, cfg: LGBMConfig):
    """Feature matrix for 0-based day indices `days` (all series). Returns DataFrame (n*len(days) rows)."""
    n = Y.shape[0]
    Yf = Y.astype(np.float64)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(Yf, axis=1)], axis=1)
    cs2 = np.concatenate([np.zeros((n, 1)), np.cumsum(Yf**2, axis=1)], axis=1)
    csz = np.concatenate([np.zeros((n, 1)), np.cumsum((Yf > 0).astype(float), axis=1)], axis=1)
    feats = {}
    for k in cfg.lags:
        feats[f"lag_{k}"] = Yf[:, days - k]
    base = days - HORIZON  # last day guaranteed known for every horizon step
    for w in cfg.windows:
        feats[f"rmean_{w}"] = _rolling_mean(cs, base, w)
    m28 = _rolling_mean(cs, base, 28)
    feats["rstd_28"] = np.sqrt(np.clip(_rolling_mean(cs2, base, 28) - m28**2, 0, None))
    feats["nzfrac_28"] = _rolling_mean(csz, base, 28)
    feats["nzfrac_112"] = _rolling_mean(csz, base, 112)
    o = origin - 1
    scale = Yf[:, o - 365 : o].mean(axis=1)
    feats["scale_365"] = np.repeat(scale[:, None], len(days), axis=1)

    c = cal.iloc[days]
    state = meta["state_id"].to_numpy()
    snap = np.stack([c[f"snap_{s}"].to_numpy() for s in state])
    feats["snap"] = snap
    feats["wday"] = np.broadcast_to(c["wday"].to_numpy(), (n, len(days)))
    feats["month"] = np.broadcast_to(c["month"].to_numpy(), (n, len(days)))
    feats["mday"] = np.broadcast_to(pd.to_datetime(c["date"]).dt.day.to_numpy(), (n, len(days)))
    feats["event"] = np.broadcast_to(c["event_name_1"].notna().to_numpy().astype(int), (n, len(days)))

    df = pd.DataFrame({k: np.asarray(v, dtype=np.float32).ravel() for k, v in feats.items()})
    for col in ["store_id", "dept_id", "cat_id", "state_id"]:
        codes = pd.Categorical(meta[col]).codes
        df[col] = np.repeat(codes, len(days)).astype(np.int16)
    cls_code = pd.Categorical(meta["sb_class"], categories=list(SB_CLASSES)).codes
    df["sb_class"] = np.repeat(cls_code, len(days)).astype(np.int16)
    return df


CAT_FEATURES = ["store_id", "dept_id", "cat_id", "state_id", "sb_class"]


def forecast_lgbm(Y: np.ndarray, meta: pd.DataFrame, cal: pd.DataFrame, origin: int, cfg: LGBMConfig | None = None) -> np.ndarray:
    """Train on the `train_days` before `origin` and predict the next HORIZON days. Returns (n, HORIZON)."""
    import lightgbm as lgb

    cfg = cfg or LGBMConfig()
    o = origin - 1
    n = Y.shape[0]
    train_days = np.arange(o - cfg.train_days, o)
    X = build_features(Y, meta, cal, train_days, origin, cfg)
    y = Y[:, train_days].astype(np.float32).ravel()
    first_sale = np.argmax(Y > 0, axis=1)
    keep = (train_days[None, :] >= first_sale[:, None]).ravel()
    ds = lgb.Dataset(X[keep], label=y[keep], categorical_feature=CAT_FEATURES, free_raw_data=True)
    booster = lgb.train(cfg.params, ds, num_boost_round=cfg.num_boost_round)
    del X, ds
    test_days = np.arange(o, o + HORIZON)
    Xt = build_features(Y, meta, cal, test_days, origin, cfg)
    pred = booster.predict(Xt).reshape(n, HORIZON)
    return np.clip(pred, 0, None)
