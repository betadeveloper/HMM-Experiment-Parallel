# HMM Out-of-Sample Trading Backtest

The trading strategy is a pre-specified long/cash rule based on the authoritative one-step-ahead HMM test forecasts.

Position rule: long (1) when predicted log return > 0; otherwise cash (0).

Transaction fee: 15.0 bps; slippage: 5.0 bps; total execution cost: 20.0 bps.

No threshold, cost, or strategy parameter was fitted to the test set.

## Results

| asset | test_observations | test_start | test_end | strategy | signal_threshold | transaction_fee_bps | slippage_bps | total_cost_bps | strategy_total_return_pct | buy_hold_total_return_pct | strategy_annualized_return_pct | buy_hold_annualized_return_pct | excess_total_return_pct | strategy_sharpe | buy_hold_sharpe | strategy_sortino | buy_hold_sortino | strategy_max_drawdown_pct | buy_hold_max_drawdown_pct | strategy_calmar | buy_hold_calmar | trades | active_days | exposure_pct | turnover_total | transaction_cost_total_pct | winning_active_days_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BTC-USD | 508 | 2024-08-12 00:00:00+00:00 | 2026-01-01 00:00:00+00:00 | long/cash; predicted log return > 0 | 0.0000 | 15.0000 | 5.0000 | 20.0000 | 41.4039 | 51.1147 | 28.2647 | 34.5342 | -9.7108 | 0.7923 | 0.8960 | 0.8442 | 0.9527 | -32.1008 | -32.1008 | 0.8805 | 1.0758 | 9 | 504 | 99.2126 | 9.0000 | 1.8000 | 50.7937 |
| ETH-USD | 508 | 2024-08-12 00:00:00+00:00 | 2026-01-01 00:00:00+00:00 | long/cash; predicted log return > 0 | 0.0000 | 15.0000 | 5.0000 | 20.0000 | 34.9445 | 17.4062 | 24.0273 | 12.2208 | 17.5383 | 0.6517 | 0.5153 | 0.7203 | 0.5490 | -55.1024 | -63.2635 | 0.4360 | 0.1932 | 33 | 488 | 96.0630 | 33.0000 | 6.6000 | 50.8197 |
| LTC-USD | 508 | 2024-08-12 00:00:00+00:00 | 2026-01-01 00:00:00+00:00 | long/cash; predicted log return > 0 | 0.0000 | 15.0000 | 5.0000 | 20.0000 | 27.2372 | 33.6736 | 18.8955 | 23.1869 | -6.4365 | 0.6126 | 0.6616 | 0.6176 | 0.6680 | -48.0849 | -49.6061 | 0.3930 | 0.4674 | 25 | 494 | 97.2441 | 25.0000 | 5.0000 | 51.6194 |
