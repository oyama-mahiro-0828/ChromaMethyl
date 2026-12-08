import numpy as np
from scipy.stats import spearmanr


def test_spearman_positive():
    x = np.arange(10, dtype=float)
    assert np.isclose(spearmanr(x, x).statistic, 1.0)


def test_mean_absolute_error():
    y = np.array([0.1, 0.2, 0.3])
    p = np.array([0.1, 0.2, 0.4])
    assert np.isclose(np.mean(np.abs(p - y)), 0.0333333333)
