# Thesis reporting scripts

Place these two Python files in the same `src/experiments/` directory as the current authoritative experiment.

## Recommended run

```bash
python3 authoritative_thesis_hmm_with_backtest_REPORTING.py
```

This runs the authoritative HMM experiment first, then the pre-specified out-of-sample long/cash backtest, and finally generates thesis-ready reporting artefacts.

## Files generated

Under `reports/authoritative_thesis_experiment/thesis_reporting/`:

- `hmm_hyperparameter_optimization_result_comparison.csv`
- `hmm_hyperparameter_optimization_result_comparison.md`
- `hmm_hyperparameter_optimization_result_comparison.html`
- `hmm_hyperparameter_optimization_result_comparison.tex`
- `model_selection_bic_heatmap.png`
- `model_selection_process.png`
- `forecasting_performance_table.csv`
- `forecasting_performance_table.md`
- `forecasting_performance_table.tex`
- `state_characteristics_thesis_table.csv`
- `state_characteristics_thesis_table.html`
- `state_characteristics_thesis_table.tex`
- `trading_performance_thesis_table.csv`
- `trading_performance_thesis_table.html`
- `trading_performance_thesis_table.tex`
- `forecasting_and_trading_performance_by_asset.png`
- `hmm_vs_buy_and_hold_equity_curves.png`

The scripts do not use the optional `tabulate` package. The reporting tables are written directly to CSV, Markdown, HTML and LaTeX.

The trading strategy remains fixed in advance: long when the one-step-ahead predicted log return is greater than zero, otherwise cash. Execution assumptions remain 15 bps transaction fee plus 5 bps slippage, for 20 bps one-way cost. No threshold or trading parameter is optimised on the test set.

The model-selection table reports the best restart for each state-count/covariance configuration according to the authoritative training-set BIC criterion. Validation RMSE and MAE are retained as forecasting diagnostics.
