import numpy as np
import pytest

from sparse_demand_fm.classify import classify_matrix, sb_class, sb_stats


def test_sb_stats_smooth_series():
    adi, cv2 = sb_stats(np.array([5, 5, 5, 5]))
    assert adi == 1.0
    assert cv2 == 0.0


def test_sb_stats_intermittent_series():
    y = np.array([0, 0, 4, 0, 0, 4, 0, 0, 4])
    adi, cv2 = sb_stats(y)
    assert adi == pytest.approx(3.0)
    assert cv2 == pytest.approx(0.0)


def test_sb_stats_all_zero():
    adi, cv2 = sb_stats(np.zeros(10))
    assert np.isinf(adi) and np.isnan(cv2)


@pytest.mark.parametrize(
    "adi,cv2,expected",
    [(1.0, 0.1, "smooth"), (1.0, 0.9, "erratic"), (2.0, 0.1, "intermittent"), (2.0, 0.9, "lumpy"), (1.32, 0.49, "lumpy")],
)
def test_sb_class_quadrants(adi, cv2, expected):
    assert sb_class(adi, cv2) == expected


def test_classify_matrix_shapes():
    Y = np.array([[3, 3, 3, 3], [0, 0, 1, 9]])
    adi, cv2, cls = classify_matrix(Y)
    assert list(cls) == ["smooth", "lumpy"]
    assert adi.shape == (2,)
