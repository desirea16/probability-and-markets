import pytest

from src.dice_game import (
    BETS,
    FOLD,
    BetSpec,
    choose_action,
    exact_edge,
    get_bet,
    simulate_edge,
)


def test_exact_edge_matches_hand_calculation():
    seven_bet = get_bet("seven")
    assert abs(seven_bet.win_prob - (6 / 36)) < 1e-12
    assert abs(exact_edge(seven_bet) - (1 / 12)) < 1e-12


@pytest.mark.parametrize("bet_name", ["high", "low", "seven"])
def test_simulation_agrees_with_exact_edge_within_standard_errors(bet_name):
    bet = get_bet(bet_name)
    mc_mean, mc_se = simulate_edge(bet, n_trials=100_000, seed=42)
    assert abs(mc_mean - exact_edge(bet)) < 4 * mc_se


def test_folds_when_all_bets_have_negative_edge():
    unfair_bets = {
        "high": BetSpec("high", lambda t: t >= 8, payout=0.5),
        "low": BetSpec("low", lambda t: t <= 6, payout=0.5),
        "seven": BetSpec("seven", lambda t: t == 7, payout=2.0),
    }
    decision = choose_action(unfair_bets, bankroll=100.0, min_edge=0.01)
    assert decision == FOLD
    assert decision.action == "FOLD"


def test_folds_when_bankroll_is_zero_or_negative():
    assert choose_action(BETS, bankroll=0.0) == FOLD
    assert choose_action(BETS, bankroll=-10.0) == FOLD


def test_unknown_bet_raises():
    with pytest.raises(ValueError):
        get_bet("eleven")
