import numpy as np

from sparse_demand_fm.config import SB_CLASSES
from sparse_demand_fm.demo import run_demo, synthetic_fixture


def test_fixture_has_only_synthetic_ids_and_all_classes():
    Y, meta, _ = synthetic_fixture()
    assert Y.shape == (8, 900)
    assert set(meta["sb_class"]) == set(SB_CLASSES)
    assert all(x.startswith("SYNTH-") for x in meta["id"])
    assert (Y >= 0).all()


def test_end_to_end_synthetic_classical_lgbm_selector_inventory():
    summary, selected = run_demo()
    assert set(summary.index) == {
        "Croston", "SBA", "TSB", "ADIDA", "IMAPA", "SeasonalNaive", "LightGBM", "Class-Selected",
    }
    assert set(selected) == set(SB_CLASSES)
    assert np.isfinite(summary.to_numpy()).all()
    assert (summary[["mase", "rmsse", "spl", "avg_stock_q90"]] >= 0).all().all()
    assert summary["cov80"].between(0, 1).all()
    assert summary["fill_rate_q90"].between(0, 1).all()
