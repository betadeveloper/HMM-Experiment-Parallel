# Thesis experiment scripts

Authoritative hourly experiments for the Master's thesis on cryptocurrency
regime detection (BTC-USD, ETH-USD, LTC-USD; 2024-01-01 to 2026-01-01;
60/20/20 chronological train/validation/test split; pooled training data;
four z-scored features: log_return, range_pct, vol_change, rolling_vol).

## Experiments

| Script | Model | Output directory |
|---|---|---|
| `hmm_experiment_hourly_baseline.py` | Fixed HMM: 4 states, diagonal covariance | `reports/hmm_experiment_hourly_baseline/` |
| `hmm_experiment_hourly.py` | Optimized HMM: BIC search over 2-6 states x 4 covariance types | `reports/hmm_experiment_hourly/` |
| `gmm_experiment_hourly.py` | GMM: BIC search over 2-6 components x 4 covariance types, min-weight degeneracy rule | `reports/gmm_experiment_hourly/` |

## Supporting scripts

| Script | Purpose |
|---|---|
| `compute_dm_statistics.py` | Diebold-Mariano tests vs random-walk benchmark (all models, identical implementation, HAC lag 24) -> `reports/dm_test_comparison.csv` |
| `compute_trading_significance.py` | Circular block bootstrap (72h blocks, 5000 reps) on trading excess returns -> `reports/trading_significance.csv` |
| `generate_fixed_hmm_visualizations.py` | 5 Fixed HMM thesis figures -> `reports/hmm_experiment_hourly_baseline/thesis_reporting/` |
| `generate_gmm_visualizations.py` | 8 GMM thesis figures -> `reports/gmm_experiment_hourly/thesis_reporting/` |
| `record_gmm_degenerate_configs.py` | Records statistics for GMM configs rejected as degenerate -> `reports/gmm_experiment_hourly/results/gmm_degenerate_config_restarts.csv` |
| `analyze_hmm_regimes.py` | Optimized-HMM regime persistence, posterior confidence, theoretical vs empirical durations, unused-state investigation, Viterbi comparison -> `reports/hmm_experiment_hourly/regime_analysis/` + 2 thesis figures |
| `generate_comparison_regime_figures.py` | Same timeline + confidence figures for Fixed HMM and GMM on identical timestamps -> per-model `thesis_reporting/` + `reports/regime_model_comparison.csv` |

## Typical run order

```bash
python3 src/experiments/hmm_experiment_hourly_baseline.py   # ~2 min
python3 src/experiments/hmm_experiment_hourly.py            # ~20-30 min
python3 src/experiments/gmm_experiment_hourly.py            # ~10-15 min
python3 src/experiments/compute_dm_statistics.py            # after experiments
python3 src/experiments/compute_trading_significance.py
python3 src/experiments/generate_fixed_hmm_visualizations.py
python3 src/experiments/generate_gmm_visualizations.py
python3 src/experiments/analyze_hmm_regimes.py                  # regime analysis + figures
python3 src/experiments/generate_comparison_regime_figures.py  # fixed/GMM comparison figures
```

## Legacy scripts

Superseded experiments (1-minute/15-minute frequencies, BTC-only variant,
older optimized versions, CPU-scaling and config sweeps) are preserved in
`archive/` for provenance and are not part of the thesis pipeline.

## Outputs

All generated outputs live under `reports/` (gitignored). Key thesis
artifacts: per-experiment `results/`, `forecasts/`, `trading/`,
`thesis_reporting/` directories, plus `reports/dm_test_comparison.csv`,
`reports/trading_significance.csv`, `reports/comprehensive_model_comparison_tables.md`,
and `reports/model_comparison_hmm_vs_gmm.md`. Per-model regime-analysis
CSVs live under each experiment's `regime_analysis/` directory; cross-model
assignment statistics are in `reports/regime_model_comparison.csv` and
`reports/regime_confidence_comparison.csv`.
