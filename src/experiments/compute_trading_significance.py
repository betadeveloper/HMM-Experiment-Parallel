from __future__ import annotations
"""
Block-bootstrap confidence intervals for trading excess returns.

For each model x asset, resamples the per-period strategy and buy-and-hold
net returns with a circular block bootstrap (block length = 72 hours) and
reports the distribution of the total excess return. This tests whether
observed excess returns are statistically distinguishable from zero —
i.e. whether trading-performance differences across models are signal or
sampling noise on a single test window.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

BLOCK_LENGTH = 72          # hours; conservative for hourly crypto returns
N_BOOTSTRAP = 5000
SEED = 20260910
ASSETS = ["BTC-USD", "ETH-USD", "LTC-USD"]

REPORTS = PROJECT_ROOT / "reports"


def circular_block_indices(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Return n indices sampled via circular block bootstrap."""
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(block)[None, :]) % n
    return idx.ravel()[:n]


def bootstrap_excess(strat: np.ndarray, bh: np.ndarray, rng) -> np.ndarray:
    """Bootstrap distribution of total excess return (strategy - buy&hold)."""
    n = len(strat)
    out = np.empty(N_BOOTSTRAP)
    for b in range(N_BOOTSTRAP):
        idx = circular_block_indices(n, BLOCK_LENGTH, rng)
        s_cum = np.prod(1.0 + strat[idx]) - 1.0
        b_cum = np.prod(1.0 + bh[idx]) - 1.0
        out[b] = s_cum - b_cum
    return out


def load_series() -> dict:
    """Return {(model, asset): (strategy_net, buy_hold_net)} per-period arrays."""
    series = {}

    # Fixed HMM baseline: single concatenated CSV, 3 equal sequential blocks
    base_file = REPORTS / "hmm_experiment_hourly_baseline/trading/fixed_hmm_all_assets_trading_backtest.csv"
    base = pd.read_csv(base_file)
    n_per = len(base) // 3
    assert len(base) == 3 * n_per, f"unexpected baseline rows: {len(base)}"
    for i, asset in enumerate(ASSETS):
        block = base.iloc[i * n_per:(i + 1) * n_per]
        series[("Fixed HMM", asset)] = (
            block["strategy_net_return"].fillna(0.0).to_numpy(),
            block["buy_hold_net_return"].to_numpy(),
        )

    # Optimized HMM: per-asset CSVs
    opt_dir = REPORTS / "hmm_experiment_hourly/trading"
    for asset in ASSETS:
        df = pd.read_csv(opt_dir / f"{asset}_trading_backtest.csv")
        series[("Optimized HMM", asset)] = (
            df["strategy_net_return"].fillna(0.0).to_numpy(),
            df["buy_hold_return"].to_numpy(),
        )

    # GMM: single concatenated CSV, 3 equal sequential blocks
    gmm_file = REPORTS / "gmm_experiment_hourly/trading/gmm_all_assets_trading_backtest.csv"
    gmm = pd.read_csv(gmm_file)
    n_per = len(gmm) // 3
    assert len(gmm) == 3 * n_per, f"unexpected gmm rows: {len(gmm)}"
    for i, asset in enumerate(ASSETS):
        block = gmm.iloc[i * n_per:(i + 1) * n_per]
        series[("GMM", asset)] = (
            block["strategy_net_return"].fillna(0.0).to_numpy(),
            block["buy_hold_net_return"].to_numpy(),
        )

    return series


def main() -> None:
    series = load_series()
    rng = np.random.default_rng(SEED)

    rows = []
    for (model, asset), (strat, bh) in sorted(series.items()):
        observed = float(np.prod(1.0 + strat) - 1.0 - (np.prod(1.0 + bh) - 1.0))
        boots = bootstrap_excess(strat, bh, rng)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        frac_pos = float(np.mean(boots > 0))
        rows.append({
            "model": model,
            "asset": asset,
            "observed_excess_return_pct": observed * 100,
            "ci95_lower_pct": lo * 100,
            "ci95_upper_pct": hi * 100,
            "bootstrap_frac_positive": frac_pos,
            "block_length_hours": BLOCK_LENGTH,
            "n_bootstrap": N_BOOTSTRAP,
        })
        print(f"{model:15s} {asset:8s} excess={observed*100:+7.2f}%  "
              f"95% CI [{lo*100:+7.2f}%, {hi*100:+7.2f}%]  P(>0)={frac_pos:.3f}")

    out = pd.DataFrame(rows)
    out_path = REPORTS / "trading_significance.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
