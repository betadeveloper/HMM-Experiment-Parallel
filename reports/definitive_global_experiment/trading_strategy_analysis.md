## 📊 CROSS-CRYPTOCURRENCY TRADING STRATEGY ANALYSIS

### **Overall Performance**
The HMM-based trading strategy underperformed buy-and-hold across all three cryptocurrencies
in the test period. This indicates that regime detection alone does not provide sufficient
economic value for profitable trading, even though the model may have statistical predictive power.

### **Asset-by-Asset Analysis**

**BTC-USD:**
- Strategy Return: -15.37% vs B&H: 51.11%
- Annualized Excess Return: -28.65% (underperformed B&H by 28.65 percentage points annually)
- Sharpe Ratio: -0.476 (negative, indicating poor risk-adjusted returns)
- Win Rate: 6.47% (percentage of days with positive strategy returns)

**ETH-USD:**
- Strategy Return: -44.94% vs B&H: 17.41%
- Annualized Excess Return: -37.42% (underperformed B&H by 37.42 percentage points annually)
- Sharpe Ratio: -1.009 (negative, indicating poor risk-adjusted returns)
- Win Rate: 12.55% (percentage of days with positive strategy returns)

**LTC-USD:**
- Strategy Return: -45.58% vs B&H: 33.67%
- Annualized Excess Return: -44.41% (underperformed B&H by 44.41 percentage points annually)
- Sharpe Ratio: -1.171 (negative, indicating poor risk-adjusted returns)
- Win Rate: 2.75% (percentage of days with positive strategy returns)

### **Win Rate Definition**
The reported win rate is defined as the percentage of trading days with positive strategy returns.
This is NOT the percentage of profitable trades, NOR the percentage of long positions that were profitable.
A 50% win rate is NOT the random benchmark for trading strategies - strategies can be profitable
with <50% win rate if winners are large, or unprofitable with >50% win rate if losses are large.

### **Which Coin Benefits Most?**
**Best Performance:** BTC-USD with -15.37% return
**Worst Performance:** LTC-USD with -45.58% return

Even the best-performing asset (BTC) significantly underperformed its buy-and-hold benchmark,
indicating that the HMM strategy does not provide consistent economic value across different
cryptocurrencies. The poor performance is consistent across assets, suggesting the limitation
is in the approach rather than asset-specific characteristics.

### **Does HMM Strategy Beat Buy & Hold After Costs?**
**No.** The HMM strategy does not beat buy-and-hold for any cryptocurrency after accounting for
transaction costs (15 bps) and slippage (5 bps). Key findings:

- **BTC:** Strategy lost 15.37% while B&H gained 51.11%
- **ETH:** Strategy lost 44.94% while B&H gained 17.41%
- **LTC:** Strategy lost 45.58% while B&H gained 33.67%

The negative alpha values (ranging from -28.65% to -44.41%) confirm that the strategy underperforms
the passive benchmark across all assets. The low win rates (2.75% to 12.55%) indicate the regime
signals do not provide reliable directional predictions.

### **Cross-Cryptocurrency Comparison**
The performance pattern is consistent across assets:

1. **Consistent Underperformance:** All three assets show negative strategy returns while
   buy-and-hold achieved positive returns during the same period.

2. **Low Win Rates:** All assets have win rates below 13%, indicating the regime signals
   are not reliably predictive of price direction.

3. **Negative Sharpe Ratios:** All assets have negative Sharpe ratios, confirming poor
   risk-adjusted performance.

4. **High Drawdowns:** Strategy drawdowns range from -30% to -62%, comparable to or worse
   than buy-and-hold drawdowns.

5. **Turnover Variation:** ETH has the highest turnover (31.76%), suggesting more frequent
   position changes, while LTC has the lowest (7.45%), indicating fewer trading signals.

The consistency of poor performance across BTC, ETH, and LTC suggests that the limitation
is fundamental to the HMM regime-detection approach rather than asset-specific factors.
This is a scientifically valid negative finding - regime detection alone is insufficient for
profitable cryptocurrency trading.

### **Key Insight: Predictive Accuracy vs Economic Profitability**
The results demonstrate a critical distinction between statistical forecasting accuracy and
economic profitability. Even if the HMM achieves low RMSE in one-step-ahead forecasts,
this does not translate into superior trading performance because:

1. **Timing:** Regime transitions may be too brief to capture profitably
2. **Persistence:** Bull regimes in the 2-state model average only 1 day, too short for
   practical trading after accounting for transaction costs
3. **Transaction Costs:** 20 bps per trade erodes profits from short-lived regimes
4. **Signal Lag:** One-period signal lag reduces ability to capture rapid regime changes
5. **Market Efficiency:** Cryptocurrency markets may be too efficient for simple regime
   strategies to consistently generate alpha

This distinction is important for future research - additional features, market microstructure
information, or alternative modeling approaches may be needed to bridge the gap between
statistical prediction and economic profitability.
