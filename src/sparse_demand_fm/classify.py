"""Syntetos-Boylan demand classification (ADI and squared CV of non-zero sizes)."""

from __future__ import annotations

import numpy as np

from .config import ADI_CUT, CV2_CUT


def sb_stats(y: np.ndarray) -> tuple[float, float]:
    """Return (ADI, CV^2) of a 1-D demand vector.

    ADI is the number of periods divided by the number of non-zero periods
    (average spacing between demands). CV^2 is the squared coefficient of
    variation of the non-zero demand sizes (population std).
    """
    y = np.asarray(y, dtype=float)
    nz = y[y > 0]
    if nz.size == 0:
        return float("inf"), float("nan")
    adi = y.size / nz.size
    if nz.size == 1:
        return adi, 0.0
    cv2 = float((nz.std() / nz.mean()) ** 2)
    return float(adi), cv2


def sb_class(adi: float, cv2: float, adi_cut: float = ADI_CUT, cv2_cut: float = CV2_CUT) -> str:
    """Map (ADI, CV^2) to one of smooth / erratic / intermittent / lumpy."""
    if adi < adi_cut:
        return "smooth" if cv2 < cv2_cut else "erratic"
    return "intermittent" if cv2 < cv2_cut else "lumpy"


def classify_matrix(Y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify every row of a (n_series, n_days) matrix."""
    stats = [sb_stats(row) for row in Y]
    adi = np.array([s[0] for s in stats])
    cv2 = np.array([s[1] for s in stats])
    cls = np.array([sb_class(a, c) for a, c in zip(adi, cv2)])
    return adi, cv2, cls
