from __future__ import annotations

"""
Recompute Diebold-Mariano test statistics for all three hourly experiments
using an identical loss-differential definition and HAC correction.

Methodology (identical for every model):
- Loss differential: d_t = L(benchmark_t) - L(model_t), squared-error loss
- Benchmark: random-walk / no-change price forecast  =>  rhat_{t+1} = 0
- HAC long-run variance with lag = 24 (one day of hourly observations).
  Loss differentials exhibit serial dependence (Ljung-Box rejects
  white noise for 8 of 9 model-asset series), consistent with volatility
  clustering; a 24-hour lag captures daily dependence while remaining
  conservative. Results are qualitatively identical at lags 0/5/24.
- Harvey-Leybourne-Newbold finite-sample correction
- Two-sided p-value from the standard normal distribution

Forecast-origin alignment:
- The optimized HMM produces a forecast for every test observation (n = 3504),
  including the first test candle using the filtered state carried over from
  train+validation.
- The baseline HMM and GMM produce one-step-ahead forecasts for test
  observations 2..N (n = 3503).
- To keep loss differentials comparable across models, the optimized HMM's
  first forecast row is dropped so all models are evaluated on the same
  3,503 forecast origins.

Outputs:
- reports/<experiment>/results/dm_test_results.csv   (per experiment)
- reports/dm_test_comparison.csv                      (all models vs RW)
- reports/pairwise_dm_comparison.csv                  (model vs model)

Pairwise tests: for each asset, the squared-error loss differentials of two
models are compared directly (e.g. Optimized HMM vs Fixed HMM) on the same
3,503 aligned forecast origins, using the identical HAC/HLN procedure. A
positive DM statistic means the first-listed model has lower mean squared
error than the second.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.hmm_experiment_hourly import (
    HourlyThesisExperiment,
)

REPORTS = PROJECT_ROOT / "reports"

EXPERIMENTS = {
    "Fixed HMM (baseline)": REPORTS / "hmm_experiment_hourly_baseline",
    "Optimized HMM": REPORTS / "hmm_experiment_hourly",
    "GMM": REPORTS / "gmm_experiment_hourly",
}

ASSETS = ["BTC-USD", "ETH-USD", "LTC-USD"]

# Ordered model pairs for direct head-to-head DM tests. The first model is
# the "candidate"; a positive DM statistic favours it over the second.
PAIRWISE = [
    ("Optimized HMM", "Fixed HMM (baseline)"),
    ("GMM", "Fixed HMM (baseline)"),
    ("GMM", "Optimized HMM"),
]

# HAC lag for the long-run variance estimator: 24 hourly observations
# (one day), matching the daily volatility-clustering horizon.
HAC_LAG = 24

# All forecast CSVs are expected to contain actual_return on the original
# (unstandardised) scale. The GMM experiment was re-run after fixing its
# un-standardisation bug, so no correction is applied here.


def load_forecasts(exp_dir: Path, asset: str) -> pd.DataFrame:
    path = exp_dir / "forecasts" / f"{asset}_test_forecasts.csv"
    df = pd.read_csv(path)
    return df


def align_optimized(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the first forecast row (unique to the optimized HMM) so that all
    models are evaluated on the same forecast origins."""
    if "date" in df.columns and len(df) == 3504:
        return df.iloc[1:].reset_index(drop=True)
    return df


def forecast_errors(exp_dir: Path, asset: str, model_name: str) -> np.ndarray:
    """Return aligned forecast errors e_t = actual - predicted."""
    fc = load_forecasts(exp_dir, asset)
    if model_name == "Optimized HMM":
        fc = align_optimized(fc)
    predicted = fc["predicted_return"].to_numpy(dtype=float)
    actual = fc["actual_return"].to_numpy(dtype=float)
    n = min(len(predicted), len(actual))
    return actual[:n] - predicted[:n], actual[:n]


def main() -> None:
    all_rows = []
    error_store: dict = {}
    actual_store: dict = {}

    for model_name, exp_dir in EXPERIMENTS.items():
        rows = []
        for asset in ASSETS:
            errors, actual = forecast_errors(exp_dir, asset, model_name)
            error_store[(model_name, asset)] = errors
            actual_store[(model_name, asset)] = actual

            n = len(errors)

            # Random-walk benchmark: rhat = 0  =>  e_t = actual
            rw_errors = actual - 0.0

            dm_stat, dm_p, mean_loss_diff = HourlyThesisExperiment.dm_test(
                errors,
                rw_errors,
                loss="squared",
                lag=HAC_LAG,
            )

            rmse = float(np.sqrt(np.mean(errors**2)))
            rw_rmse = float(np.sqrt(np.mean(rw_errors**2)))

            row = {
                "model": model_name,
                "asset": asset,
                "n_forecasts": int(n),
                "model_RMSE": rmse,
                "rw_RMSE": rw_rmse,
                "DM_statistic": dm_stat,
                "DM_p_value": dm_p,
                "mean_loss_difference_RW_minus_model": mean_loss_diff,
                "loss": "squared_error",
                "hac_lag": HAC_LAG,
                "correction": "Harvey-Leybourne-Newbold",
            }
            rows.append(row)
            all_rows.append(row)

            print(
                f"{model_name:20s} {asset:8s} n={n} "
                f"RMSE={rmse:.6f} RW_RMSE={rw_rmse:.6f} "
                f"DM={dm_stat:+.4f} p={dm_p:.4f}"
            )

        out = pd.DataFrame(rows)
        result_dir = exp_dir / "results"
        result_dir.mkdir(parents=True, exist_ok=True)
        out.to_csv(result_dir / "dm_test_results.csv", index=False)
        print(f"  -> saved {result_dir / 'dm_test_results.csv'}")

    combined = pd.DataFrame(all_rows)
    combined_path = REPORTS / "dm_test_comparison.csv"
    combined.to_csv(combined_path, index=False)
    print(f"\nCombined DM results saved to: {combined_path}")

    # ------------------------------------------------------------------
    # Pairwise model-vs-model DM tests on identical forecast origins
    # ------------------------------------------------------------------
    pairwise_rows = []
    for candidate, baseline in PAIRWISE:
        for asset in ASSETS:
            e_cand = error_store[(candidate, asset)]
            e_base = error_store[(baseline, asset)]
            a_cand = actual_store[(candidate, asset)]
            a_base = actual_store[(baseline, asset)]

            # Forecast-origin integrity: both models must see identical
            # realised returns on the same origins.
            if not np.allclose(a_cand, a_base, rtol=0, atol=1e-12):
                raise ValueError(
                    f"Actual-return mismatch for {candidate} vs {baseline} "
                    f"on {asset}: forecast origins are not aligned."
                )

            dm_stat, dm_p, mean_loss_diff = HourlyThesisExperiment.dm_test(
                e_cand,
                e_base,
                loss="squared",
                lag=HAC_LAG,
            )

            rmse_cand = float(np.sqrt(np.mean(e_cand**2)))
            rmse_base = float(np.sqrt(np.mean(e_base**2)))

            row = {
                "candidate_model": candidate,
                "baseline_model": baseline,
                "asset": asset,
                "n_forecasts": int(len(e_cand)),
                "candidate_RMSE": rmse_cand,
                "baseline_RMSE": rmse_base,
                "DM_statistic": dm_stat,
                "DM_p_value": dm_p,
                "mean_loss_difference_baseline_minus_candidate": mean_loss_diff,
                "loss": "squared_error",
                "hac_lag": HAC_LAG,
                "correction": "Harvey-Leybourne-Newbold",
            }
            pairwise_rows.append(row)
            print(
                f"{candidate:20s} vs {baseline:22s} {asset:8s} "
                f"RMSE {rmse_cand:.6f} vs {rmse_base:.6f} "
                f"DM={dm_stat:+.4f} p={dm_p:.4f}"
            )

    pairwise = pd.DataFrame(pairwise_rows)
    pairwise_path = REPORTS / "pairwise_dm_comparison.csv"
    pairwise.to_csv(pairwise_path, index=False)
    print(f"\nPairwise DM results saved to: {pairwise_path}")
    print(pairwise.to_string(index=False))


if __name__ == "__main__":
    main()
