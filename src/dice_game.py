"""Dice betting game: exact EV, Monte Carlo EV, Kelly sizing and a bet-or-fold policy.

Two fair six-sided dice are rolled. Each bet wins on some set of totals and pays
`payout` profit per £1 staked; a losing bet loses the £1 staked.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Callable, Mapping

import numpy as np

# The 36 equally likely (die1, die2) outcomes, reduced to their totals.
ALL_TOTALS = [a + b for a, b in product(range(1, 7), repeat=2)]


@dataclass(frozen=True)
class BetSpec:
    """A bet: which totals win, and the profit per £1 staked when it wins."""

    name: str
    wins: Callable[[int], bool]
    payout: float
    win_prob: float = field(init=False, compare=False)

    def __post_init__(self) -> None:
        if self.payout <= 0:
            raise ValueError("payout must be positive")
        # Exact probability by enumerating all 36 outcomes (no hard-coded numbers).
        p = sum(self.wins(t) for t in ALL_TOTALS) / len(ALL_TOTALS)
        object.__setattr__(self, "win_prob", p)

    @property
    def edge(self) -> float:
        """Exact expected profit per £1 staked: p*payout - (1-p)*1."""
        return self.win_prob * self.payout - (1.0 - self.win_prob)

    @property
    def kelly(self) -> float:
        """Full Kelly fraction of bankroll to stake (0 if the bet has no edge)."""
        p, b = self.win_prob, self.payout
        return max(0.0, (p * b - (1.0 - p)) / b)


# Payouts are set so that high/low have a house edge and "seven" has a player edge,
# so the bot actually has to choose (and can end up folding).
BETS: dict[str, BetSpec] = {
    "high": BetSpec("high", lambda t: t >= 8, payout=1.0),    # 15/36 to win
    "low": BetSpec("low", lambda t: t <= 6, payout=1.0),      # 15/36 to win
    "seven": BetSpec("seven", lambda t: t == 7, payout=5.5),  # 6/36 to win
}


def get_bet(name: str, bets: Mapping[str, BetSpec] = BETS) -> BetSpec:
    """Look up a bet by name, raising a clear error for unknown names."""
    try:
        return bets[name]
    except KeyError:
        raise ValueError(f"Unknown bet type: {name!r}") from None


def exact_edge(bet: BetSpec) -> float:
    """Exact expected profit per £1 staked."""
    return bet.edge


def simulate_edge(bet: BetSpec, n_trials: int = 100_000, seed: int = 42) -> tuple[float, float]:
    """Monte Carlo estimate of the edge per £1 staked.

    Returns (mean, standard_error). The standard error shrinks like 1/sqrt(n_trials).
    """
    if n_trials < 2:
        raise ValueError("n_trials must be at least 2")
    rng = np.random.default_rng(seed)
    totals = rng.integers(1, 7, size=n_trials) + rng.integers(1, 7, size=n_trials)
    wins_table = np.array([bet.wins(t) for t in range(13)])  # index = dice total
    pnl = np.where(wins_table[totals], bet.payout, -1.0)
    return float(pnl.mean()), float(pnl.std(ddof=1) / np.sqrt(n_trials))


@dataclass(frozen=True)
class Decision:
    """The bot's choice for one round: a bet and a stake in £, or fold."""

    bet: BetSpec | None
    stake: float = 0.0
    edge: float = 0.0

    @property
    def action(self) -> str:
        return "FOLD" if self.bet is None else f"BET:{self.bet.name}"


FOLD = Decision(bet=None)


def choose_action(
    bets: Mapping[str, BetSpec],
    bankroll: float,
    max_risk_fraction: float = 0.10,
    min_edge: float = 0.01,
    kelly_multiplier: float = 0.5,
) -> Decision:
    """Pick the bet with the highest exact edge above `min_edge`, or fold.

    Stake = kelly_multiplier * Kelly fraction * bankroll, capped at
    max_risk_fraction * bankroll. Uses exact edges (Monte Carlo is noisy).
    """
    if not (0.0 < max_risk_fraction <= 1.0):
        raise ValueError("max_risk_fraction must be in (0, 1]")
    if kelly_multiplier <= 0:
        raise ValueError("kelly_multiplier must be positive")
    if bankroll <= 0:
        return FOLD

    best: Decision = FOLD
    for bet in bets.values():
        if bet.edge <= min_edge:
            continue
        fraction = min(kelly_multiplier * bet.kelly, max_risk_fraction)
        stake = bankroll * fraction
        if stake > 0 and (best.bet is None or bet.edge > best.edge):
            best = Decision(bet=bet, stake=stake, edge=bet.edge)
    return best


if __name__ == "__main__":
    print(f"{'bet':6s} {'P(win)':>8s} {'exact edge':>11s} {'MC edge':>9s} {'MC s.e.':>8s}")
    for bet in BETS.values():
        mc, se = simulate_edge(bet)
        print(f"{bet.name:6s} {bet.win_prob:8.4f} {bet.edge:+11.4f} {mc:+9.4f} {se:8.4f}")
    for bankroll in (100.0, 5.0):
        d = choose_action(BETS, bankroll)
        print(f"Bankroll £{bankroll:>6.2f}: {d.action}, stake £{d.stake:.2f}, edge {d.edge:+.4f}/£1")
