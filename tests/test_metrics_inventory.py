import numpy as np
import pytest

from sparse_demand_fm import metrics as M
from sparse_demand_fm.inventory import simulate
from sparse_demand_fm.models_classical import dispersion_index, histories, nb_quantiles


def test_scales_and_mase():
    hist = [np.array([0.0, 2.0, 0.0, 2.0])]
    s1, s2 = M.scales(hist)
    assert s1[0] == pytest.approx(2.0)
    assert s2[0] == pytest.approx(4.0)
    y = np.array([[2.0, 0.0]])
    f = np.array([[1.0, 1.0]])
    assert M.mase(y, f, s1)[0] == pytest.approx(0.5)
    assert M.rmsse(y, f, s2)[0] == pytest.approx(0.5)


def test_pinball_zero_for_perfect_quantiles():
    y = np.array([[3.0, 3.0]])
    q = np.full((1, 2, 3), 3.0)
    assert M.pinball(y, q, [0.1, 0.5, 0.9])[0] == 0.0


def test_pinball_asymmetry():
    y = np.array([[10.0]])
    q = np.zeros((1, 1, 1))
    # under-forecast by 10 at tau=0.9 costs 9
    assert M.pinball(y, q, [0.9])[0] == pytest.approx(9.0)


def test_coverage_inclusive_of_zero_band():
    levels = [0.1, 0.5, 0.9]
    y = np.array([[0.0, 0.0, 5.0]])
    q = np.zeros((1, 3, 3))
    assert M.coverage(y, q, levels)[0] == pytest.approx(2 / 3)


def test_simulate_perfect_foresight():
    d = np.array([[1.0, 0.0, 3.0]])
    out = simulate(d, d)
    assert out["served"][0] == 4.0
    assert out["avg_stock"][0] == 0.0
    assert out["stockout_days"][0] == 0.0


def test_simulate_carry_over_and_lost_sales():
    d = np.array([[0.0, 5.0]])
    S = np.array([[2.0, 1.0]])
    out = simulate(d, S)
    # day1: stock 2, sell 0, carry 2; day2: max(2,1)=2, sell 2 of 5
    assert out["served"][0] == 2.0
    assert out["avg_stock"][0] == pytest.approx(1.0)
    assert out["stockout_days"][0] == 1.0


def test_nb_quantiles_monotone_and_zero_mean():
    mean = np.array([[0.0, 1.0, 4.0]])
    q = nb_quantiles(mean, np.array([2.0]), [0.1, 0.5, 0.9])
    assert np.all(q[0, 0] == 0)
    assert np.all(np.diff(q[0, 1:], axis=-1) >= 0)
    pois = nb_quantiles(np.array([[4.0]]), np.array([1.0]), [0.5])
    assert pois[0, 0, 0] == 4.0


def test_histories_strip_leading_zeros_and_respect_origin():
    Y = np.array([[0, 0, 1, 2, 3, 4], [5, 0, 0, 1, 0, 9]], dtype=float)
    h = histories(Y, origin=5)  # history = days 1..4
    assert list(h[0]) == [1.0, 2.0]
    assert list(h[1]) == [5.0, 0.0, 0.0, 1.0]
    assert dispersion_index(h).shape == (2,)
