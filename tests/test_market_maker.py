import pytest

from src.market_maker import exact_pnl_per_step, simulate


def test_break_even_half_spread():
    q = 0.25
    j = 1.0
    h_break_even = q * j
    assert abs(exact_pnl_per_step(h_break_even, q, jump=j)) < 1e-12


def test_simulation_matches_exact_pnl_within_standard_errors():
    q, h, j = 0.2, 0.1, 1.0
    exact = exact_pnl_per_step(h, q, jump=j)
    res = simulate(h, q, jump=j, n_steps=100_000, seed=42)
    assert abs(res["pnl_per_step"] - exact) < 4 * res["std_error"]


def test_informed_traders_abstain_when_jump_not_greater_than_half_spread():
    # When jump == half_spread, informed profit is h - j == 0, so exact PnL is (1 - q) * h
    q, h, j = 0.4, 0.5, 0.5
    assert abs(exact_pnl_per_step(h, q, jump=j) - (1.0 - q) * h) < 1e-12


def test_invalid_market_maker_inputs_raise():
    with pytest.raises(ValueError):
        exact_pnl_per_step(-0.1, 0.2, jump=1.0)
    with pytest.raises(ValueError):
        simulate(0.1, 1.5, jump=1.0)
