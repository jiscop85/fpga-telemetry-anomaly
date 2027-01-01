import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier

from fpga_anomaly import golden
from fpga_anomaly.__main__ import build, simulate


def test_lg():
    assert golden.lg(0) == 0
    assert golden.lg(1) == 8
    assert golden.lg(1024) == 88
    assert golden.lg(1536) == 92


def test_rtl_matches_reference_on_random_streams(tmp_path):
    rng = np.random.default_rng(0)
    streams = {}
    for i in range(60):
        n = int(rng.integers(2, 200))
        values = np.cumsum(rng.integers(-2000, 2000, n)) * int(rng.integers(0, 2) * 20 + 1)
        values[rng.random(n) < 0.1] = 0
        values = np.clip(values, -2**23, 2**23 - 1)
        gaps = np.r_[0, rng.integers(1, 50, n - 1)]
        streams[i] = (values, gaps, int(rng.integers(0, 9)), 1)
    X = golden.feature_table(streams).to_numpy()
    y = (X[:, 5] > np.median(X[:, 5])).astype(int)
    model = GradientBoostingClassifier(n_estimators=8, max_depth=3).fit(X, y)
    rom = golden.export_trees(model, 3)
    build(rom, 8, 3, 0, tmp_path)
    try:
        response = simulate(streams, tmp_path)
    except SystemExit as missing:
        pytest.skip(str(missing))
    assert (response[:, 4:] == X).all()
    assert (response[:, 1] == [golden.predict(x, *rom, 3) for x in X]).all()
    assert (response[:, 2] == (response[:, 1] >= 0)).all()
    assert (response[:, 3] == 8 * (2 * 3 + 2) + 3).all()
