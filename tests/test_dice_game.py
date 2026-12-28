from src.dice_game import decide_action, exact_ev_sum_ge_8, simulate_ev_sum_ge_8


def test_exact_ev_matches_hand_calculation():
    assert abs(exact_ev_sum_ge_8(win_profit=1.5, loss_amount=1.0) - (0.50 / 12)) < 1e-9


def test_simulation_converges_to_exact_ev():
    exact = exact_ev_sum_ge_8(win_profit=1.5, loss_amount=1.0)
    sim = simulate_ev_sum_ge_8(n_trials=200_000, win_profit=1.5, loss_amount=1.0, seed=42)
    assert abs(sim - exact) < 0.02


def test_decide_action_thresholds():
    assert decide_action(0.05) == "BET"
    assert decide_action(0.0) == "FOLD"
    assert decide_action(-0.1) == "FOLD"
