import numpy as np
import pytest

from src.bankroll_sim import SimConfig, max_drawdown, simulate_paths, summarise


def test_simulate_paths_shape_and_starting_bankroll():
    cfg = SimConfig(n_paths=20, n_rounds=30, starting_bankroll=100.0, seed=123)
    paths = simulate_paths(cfg)
    assert paths.shape == (20, 31)
    assert np.all(paths[:, 0] == 100.0)


def test_max_drawdown_known_path():
    path = np.array([100.0, 120.0, 90.0, 110.0])
    # Peak is 120, drop to 90 is (120 - 90) / 120 = 0.25
    assert abs(max_drawdown(path) - 0.25) < 1e-12


def test_summarise_returns_expected_keys():
    cfg = SimConfig(n_paths=25, n_rounds=40, starting_bankroll=100.0, seed=7)
    paths = simulate_paths(cfg)
    summary = summarise(paths)
    expected_keys = {
        "median_final",
        "p05_final",
        "p95_final",
        "prob_end_below_start",
        "prob_ever_halved",
        "median_max_drawdown",
    }
    assert set(summary.keys()) == expected_keys


def test_invalid_sim_config_raises():
    with pytest.raises(ValueError):
        simulate_paths(SimConfig(n_paths=0))
    with pytest.raises(ValueError):
        simulate_paths(SimConfig(starting_bankroll=-5.0))
