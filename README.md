# HMM-Experiment-Parallel

Master's thesis codebase: **crypto regime detection and return forecasting**
with Hidden Markov Models and Gaussian Mixture Models on hourly
BTC-USD / ETH-USD / LTC-USD data (2024-01-01 to 2026-01-01).

Licensed under the [Apache License 2.0](LICENSE).

## Models compared

| Script | Model | Output directory |
|---|---|---|
| `src/experiments/hmm_experiment_hourly_baseline.py` | Fixed HMM: 4 states, diagonal covariance | `reports/hmm_experiment_hourly_baseline/` |
| `src/experiments/hmm_experiment_hourly.py` | Optimized HMM: BIC search over 2-6 states x 4 covariance types | `reports/hmm_experiment_hourly/` |
| `src/experiments/gmm_experiment_hourly.py` | GMM: BIC search over 2-6 components x 4 covariance types | `reports/gmm_experiment_hourly/` |

All experiments share the same data pipeline (`src/data_loader.py`,
Coinbase Exchange candles, cached in `data/cache/`), the same four
z-scored features (`log_return`, `range_pct`, `vol_change`,
`rolling_vol` with a 24h window), the same 60/20/20 chronological
train/validation/test split, and the same trading rules.

## Setup

```bash
pip install -r requirements.txt
```

## Running the pipeline

See `src/experiments/THESIS_REPORTING_README.md` for the full run order
and per-script descriptions. In short:

```bash
python3 src/experiments/hmm_experiment_hourly_baseline.py   # ~2 min
python3 src/experiments/hmm_experiment_hourly.py            # ~20-30 min
python3 src/experiments/gmm_experiment_hourly.py            # ~10-15 min
python3 src/experiments/compute_dm_statistics.py
python3 src/experiments/compute_trading_significance.py
python3 src/experiments/analyze_hmm_regimes.py
python3 src/experiments/generate_comparison_regime_figures.py
```

## Repository layout

```
src/
  data_loader.py            # Coinbase candle fetching + local cache
  metrics.py                # AIC / BIC / Diebold-Mariano helpers
  experiments/              # thesis experiment + reporting scripts
archive/                    # superseded experiments (1-min/15-min, BTC-only, ...)
reports/                    # all generated outputs (gitignored, reproducible)
data/cache/                 # cached market data (gitignored)
```

## Key result artifacts (under `reports/`)

- `dm_test_comparison.csv`, `pairwise_dm_comparison.csv` — forecast
  significance tests vs random walk and model-vs-model
- `trading_significance.csv` — block-bootstrap 95% CIs on excess returns
- `comprehensive_model_comparison_tables.md` — consolidated thesis tables
- `regime_model_comparison.csv`, `regime_confidence_comparison.csv` —
  cross-model regime-assignment statistics
- Per-experiment `results/`, `forecasts/`, `trading/`, `regime_analysis/`,
  `thesis_reporting/` directories
