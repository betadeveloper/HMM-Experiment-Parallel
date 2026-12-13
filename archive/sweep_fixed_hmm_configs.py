from __future__ import annotations
"""
Sensitivity sweep over FIXED HMM configurations.

Runs the identical baseline pipeline (same data, features, splits, restarts,
trading rules) for alternative fixed configurations — different covariance
structures at 3 states, and different state counts at diagonal covariance —
to test whether the baseline conclusions depend on the specific fixed choice.

Each variant writes to its own output directory; the official baseline
(diag, 3 states) is NOT overwritten.
"""

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.authoritative_thesis_hmm_experiment_HOURLY_BASELINE import (
    BaselineHourlyConfig,
    BaselineHourlyExperiment,
)

# (n_states, covariance_type, label)
VARIANTS = [
    (3, "tied", "3states_tied"),
    (3, "full", "3states_full"),
    (3, "spherical", "3states_spherical"),
    (2, "diag", "2states_diag"),
    (4, "diag", "4states_diag"),
]

SWEEP_ROOT = "reports/fixed_hmm_config_sweep"


def collect_metrics(label: str, out_dir: str) -> dict:
    """Collect test metrics + trading summary for a completed run."""
    row = {"config": label, "output_dir": out_dir}

    forecast_dir = Path(out_dir) / "forecasts"
    rmses, maes, dirs = [], [], []
    for asset in ["BTC-USD", "ETH-USD", "LTC-USD"]:
        f = forecast_dir / f"{asset}_test_forecasts.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        pred = df["predicted_return"].to_numpy()
        act = df["actual_return"].to_numpy()
        rmses.append(float(((act - pred) ** 2).mean() ** 0.5))
        maes.append(float(abs(act - pred).mean()))
        import numpy as np
        dirs.append(float((np.sign(pred) == np.sign(act)).mean()))
    if rmses:
        row.update({
            "avg_test_rmse": sum(rmses) / len(rmses),
            "avg_test_mae": sum(maes) / len(maes),
            "avg_directional_acc": sum(dirs) / len(dirs),
        })

    trading_file = Path(out_dir) / "trading" / "fixed_hmm_trading_performance_summary.csv"
    if trading_file.exists():
        t = pd.read_csv(trading_file)
        row["avg_strategy_return_pct"] = float(t["strategy_total_return_pct"].mean())
        row["avg_excess_return_pct"] = float(t["excess_return_pct"].mean())
        row["avg_strategy_sharpe"] = float(t["strategy_sharpe"].mean())
        row["avg_trades"] = float(t["trades"].mean())

    # Training BIC from restarts file
    restarts_file = Path(out_dir) / "results" / "baseline_restarts.csv"
    if restarts_file.exists():
        r = pd.read_csv(restarts_file)
        bic_col = "BIC" if "BIC" in r.columns else r.columns[-1]
        row["train_bic"] = float(r[bic_col].min())

    return row


def main() -> None:
    rows = []

    # Include the official baseline (3-state diag) for a complete table
    rows.append(collect_metrics("3states_diag (official baseline)",
                                "reports/authoritative_thesis_experiment_hourly_baseline"))

    for n_states, cov, label in VARIANTS:
        out_dir = f"{SWEEP_ROOT}/{label}"
        print("\n" + "=" * 80)
        print(f"RUNNING FIXED HMM VARIANT: {label} "
              f"(n_states={n_states}, covariance={cov})")
        print("=" * 80)

        cfg = BaselineHourlyConfig(
            n_states=n_states,
            covariance_type=cov,
            output_dir=out_dir,
        )
        experiment = BaselineHourlyExperiment(cfg)
        experiment.run()

        rows.append(collect_metrics(label, out_dir))

    summary = pd.DataFrame(rows)
    summary_path = Path(SWEEP_ROOT) / "sweep_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 80)
    print("FIXED HMM CONFIG SWEEP COMPLETE")
    print("=" * 80)
    print(summary.to_string(index=False))
    print(f"\nSaved {summary_path}")


if __name__ == "__main__":
    main()
