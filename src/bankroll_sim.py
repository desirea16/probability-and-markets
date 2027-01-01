"""Simulate many bankroll paths for the dice bot and summarise risk and growth."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")  # save plots without needing a display
import matplotlib.pyplot as plt
import numpy as np

from src.dice_game import BETS, BetSpec, choose_action


@dataclass(frozen=True)
class SimConfig:
    n_paths: int = 1000
    n_rounds: int = 500
    starting_bankroll: float = 100.0
    max_risk_fraction: float = 0.10
    min_edge: float = 0.01
    kelly_multiplier: float = 0.5
    seed: int = 42


def simulate_paths(config: SimConfig = SimConfig(), bets: Mapping[str, BetSpec] = BETS) -> np.ndarray:
    """Return bankrolls with shape (n_paths, n_rounds + 1); column 0 is the start."""
    if config.n_paths <= 0 or config.n_rounds <= 0:
        raise ValueError("n_paths and n_rounds must be positive")
    if config.starting_bankroll <= 0:
        raise ValueError("starting_bankroll must be positive")

    rng = np.random.default_rng(config.seed)
    totals = rng.integers(1, 7, size=(config.n_paths, config.n_rounds)) + rng.integers(
        1, 7, size=(config.n_paths, config.n_rounds)
    )
    paths = np.empty((config.n_paths, config.n_rounds + 1))
    paths[:, 0] = config.starting_bankroll

    for i in range(config.n_paths):
        bankroll = config.starting_bankroll
        for t in range(config.n_rounds):
            d = choose_action(
                bets, bankroll, config.max_risk_fraction, config.min_edge, config.kelly_multiplier
            )
            if d.bet is not None:
                bankroll += d.stake * d.bet.payout if d.bet.wins(int(totals[i, t])) else -d.stake
            paths[i, t + 1] = bankroll
    return paths


def max_drawdown(path: np.ndarray) -> float:
    """Largest peak-to-trough fall as a fraction of the peak."""
    peaks = np.maximum.accumulate(path)
    return float(np.max((peaks - path) / peaks))


def summarise(paths: np.ndarray) -> dict[str, float]:
    start = paths[0, 0]
    final = paths[:, -1]
    return {
        "median_final": float(np.median(final)),
        "p05_final": float(np.percentile(final, 5)),
        "p95_final": float(np.percentile(final, 95)),
        "prob_end_below_start": float(np.mean(final < start)),
        "prob_ever_halved": float(np.mean(paths.min(axis=1) <= 0.5 * start)),
        "median_max_drawdown": float(np.median([max_drawdown(p) for p in paths])),
    }


def plot_fan_chart(paths: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    x = np.arange(paths.shape[1])
    lo, med, hi = np.percentile(paths, [5, 50, 95], axis=0)
    plt.figure(figsize=(8, 4.5))
    for p in paths[:5]:
        plt.plot(x, p, color="grey", alpha=0.35, linewidth=0.8)
    plt.fill_between(x, lo, hi, alpha=0.25, label="5th-95th percentile")
    plt.plot(x, med, linewidth=2, label="median")
    plt.axhline(paths[0, 0], color="black", linestyle=":", linewidth=1)
    plt.title(f"Dice bot bankroll across {paths.shape[0]} simulated paths")
    plt.xlabel("Round")
    plt.ylabel("Bankroll (£)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_kelly_comparison(base: SimConfig, multipliers: list[float], output_path: Path) -> dict[float, dict]:
    """Typical (geometric-mean) bankroll for different fractions of Kelly: over-betting hurts."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    plt.figure(figsize=(8, 4.5))
    for m in multipliers:
        paths = simulate_paths(replace(base, kelly_multiplier=m))
        results[m] = summarise(paths)
        geo_mean = np.exp(np.mean(np.log(np.maximum(paths, 1e-9)), axis=0))  # smooth "typical" growth
        plt.plot(geo_mean, linewidth=1.8, label=f"{m:g} x Kelly")
    plt.title("Typical bankroll by bet size (multiples of the Kelly stake)")
    plt.xlabel("Round")
    plt.ylabel("Geometric-mean bankroll (£)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return results


if __name__ == "__main__":
    cfg = SimConfig()
    paths = simulate_paths(cfg)
    plot_fan_chart(paths, Path("notes/bankroll_fan_chart.png"))
    print(f"Half-Kelly, {cfg.n_paths} paths x {cfg.n_rounds} rounds, start £{cfg.starting_bankroll:.0f}")
    for k, v in summarise(paths).items():
        print(f"  {k:22s} {v:10.3f}")

    print("\nEffect of bet size (multiples of Kelly):")
    comp = plot_kelly_comparison(cfg, [0.5, 1.0, 2.0, 4.0], Path("notes/kelly_comparison.png"))
    print(f"  {'x Kelly':>8s} {'median':>9s} {'p05':>8s} {'p95':>9s} {'P(end<start)':>13s} {'med maxDD':>10s}")
    for m, s in comp.items():
        print(f"  {m:8g} {s['median_final']:9.2f} {s['p05_final']:8.2f} {s['p95_final']:9.2f} "
              f"{s['prob_end_below_start']:13.3f} {s['median_max_drawdown']:10.3f}")
