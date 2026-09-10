# Daily vs Hourly HMM Trading Backtest Comparison

## Summary

This document compares the results of the HMM-based trading strategy using daily versus hourly data frequency.

## Key Differences in Experimental Setup

| Aspect | Daily Data | Hourly Data |
|--------|-----------|-------------|
| **Data Period** | 2019-01-01 to 2026-01-01 | 2024-01-01 to 2026-01-01 |
| **Test Period** | 2024-08-12 to 2026-01-01 | 2025-08-07 to 2026-01-01 |
| **Test Observations** | 508 per asset | 3,504 per asset |
| **Rolling Vol Window** | 20 days | 24 hours (1 day) |
| **Transaction Fee** | 15 bps | 10 bps |
| **Slippage** | 5 bps | 3 bps |
| **Total Cost** | 20 bps | 13 bps |
| **Annualisation** | 365 days | 8,760 hours |

## Forecasting Performance Comparison

### Daily Data Results
| Asset | Observations | RMSE | NRMSE | Directional Hit | DM Statistic | DM p-value |
|-------|-------------|------|-------|----------------|--------------|------------|
| BTC-USD | 508 | 0.0228 | 1.0001 | 50.6% | 0.428 | 0.668 |
| ETH-USD | 508 | 0.0373 | 0.9998 | 51.2% | 0.187 | 0.852 |
| LTC-USD | 508 | 0.0417 | 0.9997 | 52.0% | 0.312 | 0.755 |

### Hourly Data Results
| Asset | Observations | RMSE | NRMSE | Directional Hit | DM Statistic | DM p-value |
|-------|-------------|------|-------|----------------|--------------|------------|
| BTC-USD | 3,504 | 0.0044 | 1.0011 | 49.7% | -1.767 | 0.077 |
| ETH-USD | 3,504 | 0.0071 | 1.0002 | 49.6% | -0.180 | 0.857 |
| LTC-USD | 3,504 | 0.0083 | 0.9999 | 49.7% | 0.332 | 0.740 |

**Forecasting Observations:**
- DM test remains statistically insignificant for all assets in both frequencies (BTC hourly is borderline at p=0.077)
- Directional hit ratio is near 50% (random) for both frequencies
- Lower absolute RMSE in hourly data due to smaller return magnitude per hour vs per day

## Trading Performance Comparison

### Daily Data Results
| Asset | Strategy Return | Buy & Hold | Excess Return | Strategy Sharpe | B&H Sharpe | Trades | Costs Paid |
|-------|----------------|-----------|--------------|-----------------|-----------|--------|------------|
| BTC-USD | 41.4% | 51.1% | -9.7% | 0.792 | 0.896 | 9 | 1.8% |
| ETH-USD | 34.9% | 17.4% | +17.5% | 0.652 | 0.515 | 33 | 6.6% |
| LTC-USD | 27.2% | 33.7% | -6.4% | 0.613 | 0.662 | 25 | 5.0% |

### Hourly Data Results
| Asset | Strategy Return | Buy & Hold | Excess Return | Strategy Sharpe | B&H Sharpe | Trades | Costs Paid |
|-------|----------------|-----------|--------------|-----------------|-----------|--------|------------|
| BTC-USD | -53.9% | -25.4% | -28.4% | -6.883 | -1.581 | 340 | 44.2% |
| ETH-USD | -53.2% | -23.1% | -30.1% | -3.417 | -0.654 | 594 | 77.2% |
| LTC-USD | -53.1% | -37.1% | -16.0% | -3.286 | -1.113 | 599 | 77.9% |

**Trading Observations:**
- Hourly strategy underperforms significantly across all assets
- Much higher trading frequency in hourly data (340-599 trades vs 9-33 trades)
- Transaction costs dominate hourly performance (44-78% of capital vs 1.8-6.6%)
- Hourly test period occurred during a bear market (all assets negative returns)
- Daily data shows mixed results: ETH outperforms B&H, BTC and LTC underperform

## Key Findings

1. **Data Frequency Impact**: Higher frequency data does not improve forecasting accuracy. DM test remains insignificant in both cases.

2. **Transaction Cost Sensitivity**: Hourly trading is severely impacted by transaction costs due to:
   - Higher trading frequency (10-60x more trades)
   - Cumulative cost impact (44-78% vs 1.8-6.6%)
   - Even with lower per-trade costs (13 bps vs 20 bps), total costs are much higher

3. **Market Period Dependence**: The hourly test period (2024-2026) was a bear market, while daily data covers a longer period including bull markets. This makes direct comparison difficult.

4. **Model Selection**: Both experiments selected 6-state full covariance models by minimum training-set BIC, consistent with the thesis protocol.

5. **Predictive Capability**: Neither frequency demonstrates statistically significant predictive advantage over random walk, confirming the original finding that HMM forecasts are not statistically superior to a simple benchmark.

## Conclusion

The hourly data experiment does not provide evidence that higher frequency data improves the HMM-based trading strategy. The increased trading frequency leads to prohibitive transaction costs, and the forecasting accuracy remains statistically indistinguishable from a random walk benchmark. The daily data approach with lower trading frequency appears more practical for implementation.
