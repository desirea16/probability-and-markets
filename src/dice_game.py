from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class BetSpec:
    name: str
    win_profit: float
    loss_amount: float = 1.0


DEFAULT_BETS: dict[str, BetSpec] = {
    "high": BetSpec(name="high", win_profit=1.5, loss_amount=1.0),    # sum >= 8 (15/36)
    "low": BetSpec(name="low", win_profit=1.5, loss_amount=1.0),      # sum <= 6 (15/36)
    "seven": BetSpec(name="seven", win_profit=5.5, loss_amount=1.0),  # sum == 7 (6/36)
}


def _win_mask(die1: np.ndarray, die2: np.ndarray, bet_name: str) -> np.ndarray:
    total = die1 + die2
    if bet_name == "high":
        return total >= 8
    if bet_name == "low":
        return total <= 6
    if bet_name == "seven":
        return total == 7
    raise ValueError(f"Unknown bet type: {bet_name}")


def exact_win_probability(bet_name: str) -> float:
    """Exact probability of winning for two fair six-sided dice."""
    if bet_name in ("high", "low"):
        return 15 / 36
    if bet_name == "seven":
        return 6 / 36
    raise ValueError(f"Unknown bet type: {bet_name}")


def exact_ev(bet: BetSpec) -> float:
    """Exact expected net profit per round for a given bet."""
    p_win = exact_win_probability(bet.name)
    p_lose = 1.0 - p_win
    return p_win * bet.win_profit - p_lose * bet.loss_amount


def simulate_ev(
    bet: BetSpec,
    n_trials: int = 100_000,
    seed: int = 42,
) -> float:
    """Monte Carlo estimate of expected net profit for a given bet."""
    if n_trials <= 0:
        raise ValueError("n_trials must be positive")
    rng = np.random.default_rng(seed)
    die1 = rng.integers(1, 7, size=n_trials)
    die2 = rng.integers(1, 7, size=n_trials)
    won = _win_mask(die1, die2, bet.name)
    payoffs = np.where(won, bet.win_profit, -bet.loss_amount)
    return float(np.mean(payoffs))


def choose_best_action(
    bets: dict[str, BetSpec],
    bankroll: float = 100.0,
    max_risk_fraction: float = 0.10,
    min_ev: float = 0.01,
    n_trials: int = 100_000,
    seed: int = 42,
) -> tuple[str, float]:
    """
    Estimate EV for affordable bets within bankroll risk limits and pick the best
    one above min_ev. Returns (action, best_ev), where action is 'FOLD' or 'BET:<name>'.
    """
    if bankroll <= 0 or not (0.0 < max_risk_fraction <= 1.0):
        return "FOLD", 0.0

    max_allowed_loss = bankroll * max_risk_fraction
    best_name: str | None = None
    best_ev = float("-inf")

    for i, (name, spec) in enumerate(bets.items()):
        if spec.loss_amount > max_allowed_loss:
            continue
        est_ev = simulate_ev(spec, n_trials=n_trials, seed=seed + i)
        if est_ev > best_ev:
            best_ev = est_ev
            best_name = name

    if best_name is None or best_ev <= min_ev:
        return "FOLD", 0.0

    return f"BET:{best_name}", best_ev


if __name__ == "__main__":
    for name, spec in DEFAULT_BETS.items():
        ex = exact_ev(spec)
        sim = simulate_ev(spec)
        print(f"{name:6s} | Exact EV: £{ex:+.4f} | Sim EV: £{sim:+.4f}")

    action, ev = choose_best_action(DEFAULT_BETS, bankroll=100.0, max_risk_fraction=0.10)
    print(f"Chosen action (£100 bankroll): {action} (EV = £{ev:+.4f})")

    small_action, small_ev = choose_best_action(DEFAULT_BETS, bankroll=5.0, max_risk_fraction=0.10)
    print(f"Chosen action (£5 bankroll):   {small_action} (EV = £{small_ev:+.4f})")
