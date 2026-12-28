import pytest

from src.dice_game import (
    DEFAULT_BETS,
    BetSpec,
    choose_best_action,
    exact_ev,
    simulate_ev,
)


@pytest.mark.parametrize("bet_name", ["high", "low", "seven"])
def test_simulation_matches_exact_ev(bet_name):
    spec = DEFAULT_BETS[bet_name]
    exact = exact_ev(spec)
    sim = simulate_ev(spec, n_trials=200_000, seed=42)
    assert abs(sim - exact) < 0.02


def test_folds_when_all_bets_have_negative_ev():
    unfair_bets = {
        "high": BetSpec(name="high", win_profit=0.5, loss_amount=1.0),
        "low": BetSpec(name="low", win_profit=0.5, loss_amount=1.0),
        "seven": BetSpec(name="seven", win_profit=2.0, loss_amount=1.0),
    }
    action, _ = choose_best_action(unfair_bets, min_ev=0.01, n_trials=50_000, seed=42)
    assert action == "FOLD"


def test_unknown_bet_raises():
    bad_bet = BetSpec(name="eleven", win_profit=5.0, loss_amount=1.0)
    with pytest.raises(ValueError):
        simulate_ev(bad_bet, n_trials=100)


def test_folds_when_loss_exceeds_bankroll_risk_limit():
    action, ev = choose_best_action(
        DEFAULT_BETS,
        bankroll=5.0,
        max_risk_fraction=0.10,
        n_trials=20_000,
        seed=42,
    )
    assert action == "FOLD"
    assert ev == 0.0
