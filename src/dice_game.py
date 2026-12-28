import numpy as np


def exact_ev_sum_ge_8(win_profit: float = 1.5, loss_amount: float = 1.0) -> float:
    """Exact expected net profit for betting on sum >= 8 with two fair six-sided dice."""
    p_win = 15 / 36
    p_lose = 1 - p_win
    return p_win * win_profit - p_lose * loss_amount


def simulate_ev_sum_ge_8(
    n_trials: int = 100_000,
    win_profit: float = 1.5,
    loss_amount: float = 1.0,
    seed: int = 42,
) -> float:
    """Monte Carlo estimate of expected net profit."""
    rng = np.random.default_rng(seed)
    die1 = rng.integers(1, 7, size=n_trials)
    die2 = rng.integers(1, 7, size=n_trials)
    won = (die1 + die2) >= 8
    payoffs = np.where(won, win_profit, -loss_amount)
    return float(np.mean(payoffs))


def decide_action(ev: float, threshold: float = 0.0) -> str:
    """Bet if expected value exceeds threshold, otherwise fold."""
    return "BET" if ev > threshold else "FOLD"


if __name__ == "__main__":
    exact = exact_ev_sum_ge_8()
    sim = simulate_ev_sum_ge_8()
    decision = decide_action(sim)
    print(f"Exact EV:     £{exact:.4f}")
    print(f"Simulated EV: £{sim:.4f}")
    print(f"Decision:     {decision}")
