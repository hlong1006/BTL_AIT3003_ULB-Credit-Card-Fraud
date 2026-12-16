"""Minimal smoke tests for P4 helpers."""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_select_threshold_f1():
    from src.p4_drift_streaming.streaming import select_threshold_f1

    y = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.8, 0.85, 0.4, 0.7])
    thr = select_threshold_f1(y, scores)
    assert 0.0 <= thr <= 1.0


def test_select_window():
    from src.p4_drift_streaming.streaming import select_window

    timestep = np.array([1, 1, 2, 2, 3, 3], dtype=int)
    y = np.array([0, 1, 0, 1, 0, 1], dtype=int)
    window = select_window([1, 2, 3], y, timestep, k=2)
    # extended backwards to satisfy min_positives (default 10)
    assert window == [1, 2, 3]
    assert len(window) <= 3


def test_labeled_timestep_mask():
    from src.p4_drift_streaming.streaming import labeled_timestep_mask

    timestep = np.array([1, 2, 3, 4])
    y = np.array([1, -1, 0, 1])
    mask = labeled_timestep_mask(timestep, y, [1, 2, 3])
    assert mask.tolist() == [True, False, True, False]


def test_psi():
    from src.p4_drift_streaming.drift import psi

    ref = np.random.default_rng(0).normal(size=1000)
    cur = np.random.default_rng(1).normal(size=1000)
    value = psi(ref, cur)
    assert np.isfinite(value)
    assert value >= 0


def test_detect_change_point():
    from src.p4_drift_streaming.drift import detect_degradation_point

    df = {
        "timestep": list(range(35, 50)),
        "f1": [0.8, 0.82, 0.79, 0.81, 0.8, 0.78, 0.8, 0.79,
               0.05, 0.04, 0.06, 0.03, 0.05, 0.04, 0.05],
    }
    import pandas as pd
    result = detect_degradation_point(pd.DataFrame(df), metric="f1", window=3)
    assert result["changepoint"] == 43