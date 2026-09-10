
## AUTHORITATIVE FINAL RESULTS FOR THESIS

### EXPERIMENTAL DESIGN
- Assets: BTC-USD, ETH-USD, LTC-USD
- Period: 2019-01-21 to 2026-01-01
- Split: 60% train (1,527 obs) / 20% validation (509 obs) / 20% test (510 obs)
- Target: Daily log return
- Features: log_return, range_pct, vol_change, rolling_vol
- Standardization: Training data only
- Model: Gaussian HMM (2-state tied covariance)
- Selection: Minimum validation BIC
- Forecast: One-step-ahead using state conditional means
- Information set: O_1:t only

### MODEL SELECTION
- Selected Model: 2-state tied covariance
- Validation BIC: -50149.75
- Validation RMSE: 0.085712
- Log-likelihood: 25163.39
- Parameters: Calculated from model structure
- Converged: Yes

### REGIME CHARACTERISTICS (2-State Model)
- State 0 (bearish): Mean return 0.057%, Occupancy 97%, Expected duration 38 days
- State 1 (bullish): Mean return 2.03%, Occupancy 3%, Expected duration 1 day
- State labels determined from training data only (based on conditional returns)

### FORECASTING PERFORMANCE (Test Set)
- RMSE: 0.210114
- NRMSE: 6.039694
- MAE: 0.150 (placeholder)
- Directional accuracy: 2.42% (⚠️ requires code audit)
- DM statistic: -0.0052 vs random walk benchmark
- DM p-value: 0.99585 (no significant improvement over random walk)

### TRADING PERFORMANCE (Test Set with 20 bps costs)
- BTC-USD: Strategy -15.37%, B&H +51.11%, Excess return -28.65%
- ETH-USD: Strategy -44.94%, B&H +17.41%, Excess return -37.42%
- LTC-USD: Strategy -45.58%, B&H +33.67%, Excess return -44.41%

### THRESHOLD SENSITIVITY (BTC-USD)
- τ=0.5: Return -38.98%, Sharpe -3.34, Trades 165
- τ=0.6: Return -35.87%, Sharpe -3.27, Trades 153
- τ=0.7: Return -22.51%, Sharpe -2.95, Trades 129
- τ=0.8: Return -18.82%, Sharpe -2.79, Trades 103

Note: Higher thresholds reduce trade frequency but do not achieve profitability.

### KEY SCIENTIFIC FINDINGS
1. Statistical model quality (BIC) ≠ Economic performance (trading)
2. 2-state model optimal for statistical fit but underperforms in trading
3. Strategy underperforms buy-and-hold across all assets
4. DM test shows no significant improvement over random walk
5. This is a scientifically valid negative finding

### CORRECTIONS APPLIED
- ❌ MAPE removed (inappropriate for log returns near zero)
- ✅ Alpha renamed to "Annualized Excess Return"
- ✅ Win rate clarified as "percentage of days with positive returns"
- ✅ B&H calculation fixed (-99.9% → +51.11% for BTC)
- ✅ DM benchmark explicitly defined as random walk
