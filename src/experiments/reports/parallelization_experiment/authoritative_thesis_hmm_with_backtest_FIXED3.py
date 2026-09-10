#!/usr/bin/env python3
"""
THESIS HMM + OUT-OF-SAMPLE TRADING BACKTEST
===========================================

Runs the existing authoritative HMM experiment first and then performs a
pre-specified, out-of-sample trading backtest using ONLY the one-step-ahead
test forecasts produced by that experiment.

Strategy
--------
Long/cash:
    position_t = 1 if predicted log return for t is > 0, else 0.

The forecast for day t is generated before the realised return for day t is
incorporated into the HMM filter, so the strategy does not use future
information.

Costs
-----
Default one-way execution-cost assumption is represented as:
    transaction fee = 15 bps
    slippage       = 5 bps
    total one-way cost = 20 bps

Cost is charged on absolute position change (turnover). These values are
configuration parameters, not fitted to the test set.

Outputs
-------
reports/authoritative_thesis_experiment/trading/
    trading_performance_summary.csv
    BTC-USD_trading_backtest.csv
    ETH-USD_trading_backtest.csv
    LTC-USD_trading_backtest.csv
    all_assets_trading_backtest.csv
    trading_config.json
    trading_performance_summary.md

The script deliberately does NOT optimise thresholds, costs, or strategy
parameters on the test set.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Change this if your authoritative HMM script has a different filename.
# Preferred authoritative HMM implementations. The first existing file is
# not automatically accepted: find_hmm_script() also verifies that it exposes
# AuthoritativeThesisExperiment. This prevents the backtest script itself from
# being selected by the fallback search.
CANDIDATE_HMM_SCRIPTS = [
    Path(__file__).with_name("authoritative_thesis_hmm_experiment_OPTIMAL_FIXED.py"),
    Path(__file__).with_name("authoritative_thesis_hmm_experiment_OPTIMAL_v2.py"),
    Path(__file__).with_name("authoritative_thesis_hmm_experiment_OPTIMAL_V2.py"),
    Path(__file__).with_name("authoritative_thesis_hmm_experiment_FIXED_v3.py"),
    Path(__file__).with_name("authoritative_thesis_hmm_experiment_FIXED_v2.py"),
    Path(__file__).with_name("authoritative_thesis_hmm_experiment_FIXED.py"),
    Path(__file__).with_name("authoritative_thesis_hmm_experiment.py"),
]

OUTPUT_DIR = PROJECT_ROOT / "reports" / "authoritative_thesis_experiment"
TRADING_DIR = OUTPUT_DIR / "trading"

ASSETS = ("BTC-USD", "ETH-USD", "LTC-USD")

# Pre-specified execution assumptions.
TRANSACTION_FEE_BPS = 15.0
SLIPPAGE_BPS = 5.0
TOTAL_COST_BPS = TRANSACTION_FEE_BPS + SLIPPAGE_BPS

# Long/cash strategy. This is fixed before evaluating the test set.
SIGNAL_THRESHOLD = 0.0

# Crypto trades continuously; 365 is therefore used for annualisation.
ANNUALISATION_DAYS = 365


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _exposes_experiment_class(path: Path) -> bool:
    """Check a candidate without executing its experiment."""
    try:
        source = path.read_text(encoding="utf-8")
        return "class AuthoritativeThesisExperiment" in source
    except OSError:
        return False


def find_hmm_script() -> Path:
    # Prefer explicitly named authoritative HMM implementations.
    for path in CANDIDATE_HMM_SCRIPTS:
        if path.exists() and path.resolve() != Path(__file__).resolve():
            if _exposes_experiment_class(path):
                return path

    # Last-resort search: only files that actually look like HMM experiment
    # implementations are eligible. In particular, never select another
    # backtest script merely because its filename contains "authoritative".
    matches = sorted(
        p for p in Path(__file__).parent.glob("*.py")
        if p.resolve() != Path(__file__).resolve()
        and "authoritative" in p.name.lower()
        and "backtest" not in p.name.lower()
        and _exposes_experiment_class(p)
    )
    if matches:
        return matches[0]

    raise FileNotFoundError(
        "Could not find an authoritative HMM script exposing "
        "AuthoritativeThesisExperiment. Put the HMM script in the same "
        "directory as this backtest script. Expected candidates:\n"
        + "\n".join(f"  {p}" for p in CANDIDATE_HMM_SCRIPTS)
    )


def load_hmm_module(path: Path):
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    spec = importlib.util.spec_from_file_location(
        "authoritative_hmm_module", str(path)
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load HMM script: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "AuthoritativeThesisExperiment"):
        raise AttributeError(
            f"{path.name} does not expose AuthoritativeThesisExperiment."
        )

    return module


def max_drawdown(equity: pd.Series) -> float:
    equity = equity.astype(float)
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(drawdown.min())


def sharpe_ratio(returns: pd.Series) -> float:
    returns = returns.astype(float)
    std = float(returns.std(ddof=1))
    if std <= 0 or not np.isfinite(std):
        return np.nan
    return float(returns.mean() / std * np.sqrt(ANNUALISATION_DAYS))


def sortino_ratio(returns: pd.Series) -> float:
    returns = returns.astype(float)
    downside = returns[returns < 0]
    if len(downside) == 0:
        return np.inf if returns.mean() > 0 else np.nan
    downside_std = float(np.sqrt(np.mean(downside.to_numpy() ** 2)))
    if downside_std <= 0 or not np.isfinite(downside_std):
        return np.nan
    return float(returns.mean() / downside_std * np.sqrt(ANNUALISATION_DAYS))


def calmar_ratio(returns: pd.Series, equity: pd.Series) -> float:
    mdd = abs(max_drawdown(equity))
    if mdd <= 0 or not np.isfinite(mdd):
        return np.nan
    total_return = float(equity.iloc[-1] - 1.0)
    years = len(returns) / ANNUALISATION_DAYS
    if years <= 0:
        return np.nan
    annual_return = float(equity.iloc[-1] ** (1.0 / years) - 1.0)
    return annual_return / mdd


def load_price_data_from_forecast_csv(asset: str, forecast: pd.DataFrame) -> pd.Series:
    """
    The authoritative forecast CSV contains actual log returns but not prices.
    Reconstruct a normalised price/equity path from log returns.

    Because log returns are additive, exp(cumsum(log_return)) gives the
    corresponding price index relative to the first test observation.
    """
    if "actual_return" not in forecast.columns:
        raise ValueError(f"{asset}: forecast file has no actual_return column.")

    log_r = pd.to_numeric(forecast["actual_return"], errors="coerce")
    if log_r.isna().any():
        raise ValueError(f"{asset}: actual_return contains non-numeric values.")

    price_index = np.exp(log_r.cumsum())
    price_index = price_index / float(price_index.iloc[0])
    return price_index


def backtest_asset(asset: str, forecast: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = {"date", "actual_return", "predicted_return"}
    missing = required.difference(forecast.columns)
    if missing:
        raise ValueError(f"{asset}: missing forecast columns: {sorted(missing)}")

    df = forecast.copy()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)

    df["actual_return"] = pd.to_numeric(df["actual_return"], errors="coerce")
    df["predicted_return"] = pd.to_numeric(df["predicted_return"], errors="coerce")
    df = df.dropna(subset=["actual_return", "predicted_return"]).reset_index(drop=True)

    if df.empty:
        raise ValueError(f"{asset}: no usable test forecasts.")

    # Convert realised log returns to simple returns for portfolio accounting.
    df["asset_simple_return"] = np.expm1(df["actual_return"])

    # Forecast made before the realised return is observed.
    df["position"] = (
        df["predicted_return"] > SIGNAL_THRESHOLD
    ).astype(float)

    # Turnover is absolute change in exposure.
    df["turnover"] = df["position"].diff().abs().fillna(df["position"].abs())

    # Costs are charged on changes in exposure.
    cost_rate = TOTAL_COST_BPS / 10_000.0
    df["transaction_cost"] = df["turnover"] * cost_rate

    df["strategy_gross_return"] = (
        df["position"] * df["asset_simple_return"]
    )
    df["strategy_net_return"] = (
        df["strategy_gross_return"] - df["transaction_cost"]
    )

    # Passive benchmark: buy-and-hold from the same test observations.
    df["buy_hold_return"] = df["asset_simple_return"]

    df["strategy_equity"] = (
        1.0 + df["strategy_net_return"]
    ).cumprod()
    df["buy_hold_equity"] = (
        1.0 + df["buy_hold_return"]
    ).cumprod()

    df["strategy_drawdown"] = (
        df["strategy_equity"] / df["strategy_equity"].cummax() - 1.0
    )
    df["buy_hold_drawdown"] = (
        df["buy_hold_equity"] / df["buy_hold_equity"].cummax() - 1.0
    )

    strategy_returns = df["strategy_net_return"]
    bh_returns = df["buy_hold_return"]

    strategy_total = float(df["strategy_equity"].iloc[-1] - 1.0)
    bh_total = float(df["buy_hold_equity"].iloc[-1] - 1.0)

    years = len(df) / ANNUALISATION_DAYS
    strategy_annual = (
        float(df["strategy_equity"].iloc[-1] ** (1.0 / years) - 1.0)
        if years > 0 else np.nan
    )
    bh_annual = (
        float(df["buy_hold_equity"].iloc[-1] ** (1.0 / years) - 1.0)
        if years > 0 else np.nan
    )

    active_days = int((df["position"] != 0).sum())
    trades = int((df["turnover"] > 0).sum())
    winning_days = int((df.loc[df["position"] != 0, "strategy_net_return"] > 0).sum())
    invested_days = int((df["position"] != 0).sum())

    summary = {
        "asset": asset,
        "test_observations": int(len(df)),
        "test_start": str(df["date"].iloc[0]),
        "test_end": str(df["date"].iloc[-1]),
        "strategy": "long/cash; predicted log return > 0",
        "signal_threshold": SIGNAL_THRESHOLD,
        "transaction_fee_bps": TRANSACTION_FEE_BPS,
        "slippage_bps": SLIPPAGE_BPS,
        "total_cost_bps": TOTAL_COST_BPS,
        "strategy_total_return_pct": strategy_total * 100.0,
        "buy_hold_total_return_pct": bh_total * 100.0,
        "strategy_annualized_return_pct": strategy_annual * 100.0,
        "buy_hold_annualized_return_pct": bh_annual * 100.0,
        "excess_total_return_pct": (strategy_total - bh_total) * 100.0,
        "strategy_sharpe": sharpe_ratio(strategy_returns),
        "buy_hold_sharpe": sharpe_ratio(bh_returns),
        "strategy_sortino": sortino_ratio(strategy_returns),
        "buy_hold_sortino": sortino_ratio(bh_returns),
        "strategy_max_drawdown_pct": max_drawdown(df["strategy_equity"]) * 100.0,
        "buy_hold_max_drawdown_pct": max_drawdown(df["buy_hold_equity"]) * 100.0,
        "strategy_calmar": calmar_ratio(strategy_returns, df["strategy_equity"]),
        "buy_hold_calmar": calmar_ratio(bh_returns, df["buy_hold_equity"]),
        "trades": trades,
        "active_days": active_days,
        "exposure_pct": (
            100.0 * active_days / len(df) if len(df) else np.nan
        ),
        "turnover_total": float(df["turnover"].sum()),
        "transaction_cost_total_pct": (
            float(df["transaction_cost"].sum()) * 100.0
        ),
        "winning_active_days_pct": (
            100.0 * winning_days / invested_days
            if invested_days else np.nan
        ),
    }

    return df, summary


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Dependency-free Markdown table writer; avoids optional tabulate dependency."""
    columns = [str(c) for c in df.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for value in row.tolist():
            if isinstance(value, (float, np.floating)) and np.isfinite(value):
                vals.append(f"{value:.4f}")
            else:
                vals.append(str(value))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_markdown_summary(summary_df: pd.DataFrame) -> None:
    lines = [
        "# HMM Out-of-Sample Trading Backtest",
        "",
        "The trading strategy is a pre-specified long/cash rule based on the "
        "authoritative one-step-ahead HMM test forecasts.",
        "",
        "Position rule: long (1) when predicted log return > 0; otherwise cash (0).",
        "",
        f"Transaction fee: {TRANSACTION_FEE_BPS:.1f} bps; "
        f"slippage: {SLIPPAGE_BPS:.1f} bps; "
        f"total execution cost: {TOTAL_COST_BPS:.1f} bps.",
        "",
        "No threshold, cost, or strategy parameter was fitted to the test set.",
        "",
        "## Results",
        "",
        dataframe_to_markdown(summary_df),
        "",
    ]
    (TRADING_DIR / "trading_performance_summary.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def audit_authoritative_outputs(experiment) -> None:
    """Refuse to backtest a forecasting run that violates the thesis protocol."""
    result_dir = Path(experiment.result_dir)
    selected_path = result_dir / "selected_model.json"
    if not selected_path.exists():
        raise FileNotFoundError(f"Missing selected model record: {selected_path}")
    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    criterion = str(selected.get("selection_criterion", ""))
    if "BIC" not in criterion.upper():
        raise RuntimeError(
            "Refusing to backtest: the authoritative model was not selected "
            "by the required minimum training-set BIC criterion."
        )
    metrics_path = result_dir / "final_forecasting_metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing final forecasting metrics: {metrics_path}")
    metrics = pd.read_csv(metrics_path)
    required = {"asset", "RMSE", "DM_statistic", "DM_p_value"}
    missing = required.difference(metrics.columns)
    if missing:
        raise RuntimeError(f"Final forecasting metrics missing columns: {sorted(missing)}")
    if set(metrics["asset"].astype(str)) != set(ASSETS):
        raise RuntimeError("Final forecasting metrics do not cover exactly BTC, ETH and LTC.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    TRADING_DIR.mkdir(parents=True, exist_ok=True)

    hmm_path = find_hmm_script()

    print("=" * 80)
    print("AUTHORITATIVE HMM + OUT-OF-SAMPLE TRADING BACKTEST")
    print("=" * 80)
    print(f"HMM script: {hmm_path}")
    print(f"Output directory: {TRADING_DIR}")
    print()
    print("Strategy: LONG if predicted next-day log return > 0; otherwise CASH")
    print(
        f"Costs: {TRANSACTION_FEE_BPS:.1f} bps fee + "
        f"{SLIPPAGE_BPS:.1f} bps slippage = {TOTAL_COST_BPS:.1f} bps"
    )
    print("No test-set parameter optimisation.")
    print()

    # Run the authoritative HMM experiment exactly as implemented.
    module = load_hmm_module(hmm_path)
    experiment = module.AuthoritativeThesisExperiment()
    experiment.run()
    audit_authoritative_outputs(experiment)

    forecast_dir = Path(experiment.forecast_dir)
    print()
    print("=" * 80)
    print("TRADING BACKTEST")
    print("=" * 80)

    all_rows = []
    summaries = []

    for asset in ASSETS:
        path = forecast_dir / f"{asset}_test_forecasts.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Expected authoritative forecast file not found: {path}"
            )

        forecast = pd.read_csv(path)
        backtest_df, summary = backtest_asset(asset, forecast)

        # The authoritative forecast CSV already contains an asset column.
        # Keep it if present; only add it when absent to avoid duplicate-column errors.
        if "asset" not in backtest_df.columns:
            backtest_df.insert(0, "asset", asset)
        else:
            backtest_df["asset"] = asset
            cols = ["asset"] + [c for c in backtest_df.columns if c != "asset"]
            backtest_df = backtest_df.loc[:, cols]
        backtest_df.to_csv(
            TRADING_DIR / f"{asset}_trading_backtest.csv",
            index=False,
        )

        all_rows.append(backtest_df)
        summaries.append(summary)

        print(f"\n{asset}")
        print(f"  Test observations: {summary['test_observations']}")
        print(
            f"  Strategy return: {summary['strategy_total_return_pct']:.2f}%"
        )
        print(
            f"  Buy & hold:      {summary['buy_hold_total_return_pct']:.2f}%"
        )
        print(
            f"  Excess return:   {summary['excess_total_return_pct']:.2f} pp"
        )
        print(f"  Strategy Sharpe: {summary['strategy_sharpe']:.4f}")
        print(f"  B&H Sharpe:      {summary['buy_hold_sharpe']:.4f}")
        print(
            f"  Strategy MDD:    {summary['strategy_max_drawdown_pct']:.2f}%"
        )
        print(f"  Trades:          {summary['trades']}")
        print(f"  Exposure:        {summary['exposure_pct']:.2f}%")
        print(
            f"  Costs paid:      {summary['transaction_cost_total_pct']:.4f}%"
        )

    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(
        TRADING_DIR / "trading_performance_summary.csv",
        index=False,
    )

    all_backtests = pd.concat(all_rows, ignore_index=True)
    all_backtests.to_csv(
        TRADING_DIR / "all_assets_trading_backtest.csv",
        index=False,
    )

    config = {
        "strategy": "long/cash",
        "signal_rule": "position=1 if predicted_log_return > 0 else 0",
        "signal_threshold": SIGNAL_THRESHOLD,
        "transaction_fee_bps": TRANSACTION_FEE_BPS,
        "slippage_bps": SLIPPAGE_BPS,
        "total_cost_bps": TOTAL_COST_BPS,
        "annualisation_days": ANNUALISATION_DAYS,
        "assets": list(ASSETS),
        "test_forecasts_source": str(forecast_dir),
        "test_parameter_optimisation": False,
        "benchmark": "buy_and_hold",
        "cost_application": "20 bps per unit of absolute position change (one-way)",
        "round_trip_cost_if_entry_and_exit_occur": "40 bps, before any additional market impact",
    }
    (TRADING_DIR / "trading_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    write_markdown_summary(summary_df)

    print()
    print("=" * 80)
    print("TRADING BACKTEST COMPLETE")
    print("=" * 80)
    print(f"Results written to: {TRADING_DIR}")
    print()
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
