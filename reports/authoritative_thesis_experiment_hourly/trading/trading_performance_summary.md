# HMM Out-of-Sample Trading Backtest - Hourly Data

The trading strategy is a pre-specified long/cash rule based on the authoritative one-step-ahead HMM test forecasts on hourly data.

Position rule: long (1) when predicted log return > 0; otherwise cash (0).

Transaction fee: 10.0 bps; slippage: 3.0 bps; total execution cost: 13.0 bps.

No threshold, cost, or strategy parameter was fitted to the test set.

## Results

| asset | test_observations | test_start | test_end | strategy | signal_threshold | transaction_fee_bps | slippage_bps | total_cost_bps | strategy_total_return_pct | buy_hold_total_return_pct | strategy_annualized_return_pct | buy_hold_annualized_return_pct | excess_total_return_pct | strategy_sharpe | buy_hold_sharpe | strategy_sortino | buy_hold_sortino | strategy_max_drawdown_pct | buy_hold_max_drawdown_pct | strategy_calmar | buy_hold_calmar | trades | active_hours | exposure_pct | turnover_total | transaction_cost_total_pct | winning_active_hours_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BTC-USD | 3504 | 2025-08-07 20:00:00+00:00 | 2026-01-01 00:00:00+00:00 | long/cash; predicted log return > 0 | 0.0000 | 10.0000 | 3.0000 | 13.0000 | -53.8502 | -25.4206 | -85.5315 | -51.9662 | -28.4296 | -6.8831 | -1.5807 | -4.2096 | -1.5115 | -54.0918 | -34.8894 | -1.5812 | -1.4895 | 340 | 1308 | 37.3288 | 340.0000 | 44.2000 | 49.0061 |
| ETH-USD | 3504 | 2025-08-07 20:00:00+00:00 | 2026-01-01 00:00:00+00:00 | long/cash; predicted log return > 0 | 0.0000 | 10.0000 | 3.0000 | 13.0000 | -53.2389 | -23.1434 | -85.0476 | -48.2152 | -30.0955 | -3.4166 | -0.6536 | -3.1053 | -0.6417 | -62.6857 | -45.7185 | -1.3567 | -1.0546 | 594 | 2363 | 67.4372 | 594.0000 | 77.2200 | 48.6669 |
| LTC-USD | 3504 | 2025-08-07 20:00:00+00:00 | 2026-01-01 00:00:00+00:00 | long/cash; predicted log return > 0 | 0.0000 | 10.0000 | 3.0000 | 13.0000 | -53.0851 | -37.0798 | -84.9243 | -68.5966 | -16.0053 | -3.2864 | -1.1131 | -3.0154 | -1.1025 | -56.7243 | -45.6983 | -1.4971 | -1.5011 | 599 | 2291 | 65.3824 | 599.0000 | 77.8700 | 48.0576 |
