"""Class-aware combinations assembled from per-series results of the component methods."""

from __future__ import annotations

import pandas as pd

def fit_selector(metrics: pd.DataFrame, val_origins, candidates, criterion: str = "spl") -> dict[str, str]:
    """Per SB class, pick the candidate with the lowest mean `criterion` on validation origins only."""
    v = metrics[metrics.origin.isin(val_origins) & metrics.method.isin(candidates)]
    best = v.groupby(["sb_class", "method"])[criterion].mean().reset_index()
    best = best.loc[best.groupby("sb_class")[criterion].idxmin()]
    return dict(zip(best.sb_class, best.method))


def apply_map(df: pd.DataFrame, mapping: dict[str, str], name: str) -> pd.DataFrame:
    """Rows of `df` belonging to the mapped method of each series' class, relabelled as `name`."""
    pick = df[df.method == df.sb_class.map(mapping)].copy()
    pick["method"] = name
    return pick
