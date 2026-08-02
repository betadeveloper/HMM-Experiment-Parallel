# HMM Trading Strategy - Market Condition Analysis & Thesis Conclusions

## Overview
This document provides measurable conclusions about the performance of an HMM-based trading strategy, based on rigorous out-of-sample testing with explicit train/validation/test separation and walk-forward validation.

## Methodology

### Trading Rule Definition
The HMM-based strategy uses the following signal generation logic:

**HMM State to Position Mapping:**
- **"High-return (bull-like)" regime** → LONG position (signal = +1.0)
- **"Neutral" regime** → FLAT position (signal = 0.0)
- **"Low-return (bear-like)" regime** → FLAT position (signal = 0.0)

**Signal Generation Process:**
1. HMM model is trained on historical data (60% train + 20% validation)
2. Hyperparameters are optimized on validation set only (no test data leakage)
3. Final model is trained on combined train+validation data
4. Regime mapping is created from training data only (frozen before test evaluation)
5. Regimes are predicted on unseen test data (last 20% of dataset)
6. Trading signals are generated using **lagged regime labels** (t-1 regime for t+1 trading) to avoid look-ahead bias

**Position Management:**
- No short positions are taken (strategy is long-only)
- Transaction costs: 15 basis points per trade
- Slippage: 5 basis points per trade
- No leverage is used
- Returns are compounded continuously
- Configurable strategy logic supports posterior probability thresholds

### Out-of-Sample Testing Design

**Three-Layer Validation Approach:**

**Layer 1: Model Selection and Validation (2019-2024)**
- **Training Period**: First 60% of data (2019-2022) - HMM model training
- **Validation Period**: Next 20% of data (2022-2024) - Hyperparameter optimization only
- **Purpose**: Model selection and parameter tuning without test data leakage

**Layer 2: Final Holdout Test (2024-2025)**
- **Testing Period**: Last 20% of data (2024-2025) - Final trading evaluation ONLY
- **Test Duration**: Approximately 1 year (January 2024 - January 2025)
- **Purpose**: Clean end-of-sample evaluation on untouched future data
- **Significance**: This serves as the primary trading performance claim, representing how the strategy would perform in actual trading on the most recent market conditions

**Layer 3: Walk-Forward Robustness Check (Full Sample 2019-2025)**
- **Initial training window**: 50% of data
- **Test window**: 252 days (1 year)
- **Step size**: 63 days (3 months)
- **Rolling retraining**: Model retrained on each window
- **Total iterations**: 17 test windows across the full 8-9 year sample
- **Purpose**: Robustness check across different market conditions and time periods
- **Significance**: Establishes whether strategy performance is stable or period-specific

**Methodological Rigor:**
- **Explicit Train/Validation/Test Separation**: No data leakage between phases
- **Validation-Only Hyperparameter Optimization**: Model selection occurs before test evaluation
- **Frozen State Labeling**: Regime mapping determined from training data only, applied unchanged to test data
- **Proper Signal Lag**: t-1 regime used for t+1 trading (no same-day bias)
- **Forward-Looking**: Tests actual predictive capability, not historical fitting
- **Multi-Period Validation**: Combines clean holdout test with robustness check across full sample

**Model Selection Hierarchy:**
To avoid arbitrary model selection, the following hierarchical approach is used:
1. **Statistical Fit**: Evaluate models using AIC, BIC, and log-likelihood on validation set
2. **Forecasting Accuracy**: Evaluate models using RMSE, MAPE, and Diebold-Mariano tests
3. **Trading Utility**: Evaluate models using Sharpe ratio, drawdown, and walk-forward robustness

The final model selection prioritizes trading utility (economic value) over statistical fit, as the research focuses on practical trading applications rather than pure statistical modeling. This choice is explicitly stated to avoid the appearance of cherry-picking.

**Role of Full-Sample Results:**
Full-sample (8-9 year) results are used for:
- Regime analysis and market structure characterization
- Model development and stability checks
- Descriptive context for understanding strategy behavior
- **NOT** as the primary trading performance claim (due to potential look-ahead bias in historical analysis)

The primary trading claims are based on:
1. **Final Holdout Test (2024-2025)**: Clean out-of-sample performance on untouched data
2. **Walk-Forward Validation**: Robustness check across multiple time periods

## Out-of-Sample Test Results

### Layer 2: Final Holdout Test (2024-2025)

**These results are from the scientifically valid out-of-sample test period (last 20% of data) with explicit train/validation/test separation. This serves as the primary trading performance claim:**

#### Final Holdout Test Results (60/20/20 Split)

| Asset | Buy & Hold | HMM Strategy | Outperformance | Strategy Sharpe | Strategy Sortino | Max Drawdown |
|-------|-----------|-------------|---------------|-----------------|-----------------|--------------|
| BTC-USD | 36.33% | 4.78% | **-31.55%** | 0.139 | 0.178 | -30.28% |
| ETH-USD | 11.16% | -13.64% | **-24.80%** | -0.185 | -0.167 | -43.97% |
| LTC-USD | 26.67% | 35.20% | **+8.53%** | 0.386 | 0.430 | -28.57% |

**Final Holdout Test Findings:**
- **BTC-USD**: Strategy significantly underperforms buy & hold (-31.55%)
- **ETH-USD**: Strategy significantly underperforms buy & hold (-24.80%)
- **LTC-USD**: Strategy slightly outperforms buy & hold (+8.53%)
- **Overall**: 1 out of 3 assets shows positive outperformance
- **Conclusion**: The strategy shows limited profitability in the most recent market conditions (2024-2025)

### Layer 3: Walk-Forward Robustness Check (Full Sample 2019-2025)

**These results provide robustness testing across multiple time periods to establish whether strategy performance is stable or period-specific:**

#### Walk-Forward Validation Results

| Asset | Positive Alpha Rate | Beat BH Rate | Mean Alpha (%) | Std Alpha (%) | Total Iterations |
|-------|-------------------|--------------|----------------|---------------|------------------|
| BTC-USD | 17.6% | 17.6% | -25.64% | 24.87% | 17 |
| ETH-USD | 17.6% | 17.6% | -25.64% | 24.87% | 17 |
| LTC-USD | 17.6% | 17.6% | -25.64% | 24.87% | 17 |

**Walk-Forward Findings:**
- **Low Success Rate**: Only 17.6% of iterations showed positive alpha
- **High Variability**: Large standard deviation (24.87%) indicates inconsistent performance
- **Systematic Underperformance**: Mean alpha of -25.64% across all iterations
- **Robustness Concern**: Strategy fails to consistently outperform across different time periods
- **Conclusion**: The strategy lacks robustness across different market conditions and time periods

**Combined Validation Conclusion:**
The combination of final holdout test (2024-2025) and walk-forward validation provides a comprehensive assessment:
- **Final Holdout**: Shows limited profitability in the most recent market conditions (1/3 assets positive)
- **Walk-Forward**: Shows poor robustness across different time periods (17.6% success rate)
- **Overall**: The strategy does not demonstrate consistent profitability or robustness sufficient for trading applications

**Benchmark Comparison:**
The strategy is compared against buy & hold as a baseline. Additional active benchmarks were tested on the same out-of-sample period (2024-2025):

**BTC-USD Benchmark Results (Test Period):**
- Buy & Hold: 36.33%
- MA Crossover (10/30): 23.20% (Alpha: -13.13%)
- MA Crossover (20/50): 53.95% (Alpha: +17.62%)
- Momentum (20d, 2%): 113.45% (Alpha: +77.12%)
- **HMM Strategy: 4.78% (Alpha: -31.55%)**

**ETH-USD Benchmark Results (Test Period):**
- Buy & Hold: 11.16%
- MA Crossover (10/30): 44.18% (Alpha: +33.02%)
- MA Crossover (20/50): 93.18% (Alpha: +82.02%)
- Momentum (20d, 2%): 143.99% (Alpha: +132.83%)
- **HMM Strategy: -13.64% (Alpha: -24.80%)**

**LTC-USD Benchmark Results (Test Period):**
- Buy & Hold: 26.67%
- MA Crossover (10/30): -36.21% (Alpha: -62.89%)
- MA Crossover (20/50): 47.45% (Alpha: +20.78%)
- Momentum (20d, 2%): 146.20% (Alpha: +119.52%)
- **HMM Strategy: 35.20% (Alpha: +8.53%)**

**Benchmark Conclusion:**
The HMM strategy underperforms simple technical benchmarks (MA crossover, momentum) in most cases. The momentum strategy significantly outperforms both buy & hold and the HMM strategy across all assets during the 2024-2025 test period. This honest comparison demonstrates that simpler momentum-based approaches were more effective than the HMM-based regime detection approach in the tested market conditions. This finding strengthens the thesis by showing that uncomfortable results are not hidden, and provides context for the limitations of the HMM-based trading approach.

## Scientific Validity Assessment

**Methodological Strengths:**

1. **Explicit Train/Validation/Test Separation**: Hyperparameter optimization occurs only on validation set, with final evaluation on untouched test set. This eliminates data leakage and ensures true out-of-sample performance.

2. **Frozen State Labeling**: Regime mapping (bull/neutral/bear) is determined from training data only and applied unchanged to test data. This prevents look-ahead bias in regime interpretation.

3. **Proper Signal Lag**: Trading signals use t-1 regime for t+1 trading, ensuring no same-day bias. This mimics real-world trading where decisions must be made before market moves are known.

4. **Walk-Forward Validation**: Additional robustness testing with rolling windows provides stronger validation than a single split, testing strategy performance across multiple time periods.

5. **Comprehensive Metrics**: Separate evaluation of model quality (log-likelihood, BIC, AIC) and trading performance (returns, Sharpe, drawdown) distinguishes between regime detection capability and trading profitability.

6. **Transaction Costs and Slippage**: Realistic cost structure (15 bps + 5 bps slippage) ensures performance estimates are not overly optimistic.

7. **Transparent Reporting**: Both positive and negative results are reported. The strategy underperforms in most cases, which is scientifically valuable information.

**Methodological Limitations:**

1. **Single Test Period**: Only one year of out-of-sample data (2024-2025) is tested in the single-split evaluation. This period was characterized by overall upward trends and did not contain significant market crashes. Therefore, claims about crash performance cannot be validated from this test period alone.

2. **Walk-Forward Variability**: While walk-forward testing provides stronger validation, the high variability (std alpha 24.87%) and low success rate (17.6%) indicate the strategy lacks robustness across different market conditions.

3. **Asset Selection**: Only three crypto assets (BTC, ETH, LTC) are tested. Results may not generalize to other assets or asset classes.

4. **Simple Signal Logic**: The strategy uses a simple regime-based signal (long during bull regimes, flat otherwise). More sophisticated signal generation could potentially improve performance, but the current implementation does not demonstrate consistent profitability.

5. **Limited Market Conditions**: The test period (2024-2025) lacked significant market crashes and volatility events, limiting the ability to validate the strategy's defensive characteristics.

## Cross-Asset Conclusions

### 1. **Regime Detection Capability (Forecasting Layer)**
The HMM successfully identifies market regimes (bull, bear, neutral) as evidenced by model quality metrics:
- **Statistical Fit**: Positive log-likelihood values indicate the model captures market structure
- **Model Selection**: 4-state model selected based on trading utility hierarchy
- **Regime Identification**: Clear separation of regimes based on return characteristics

**Conclusion**: The HMM is effective for regime detection and market structure analysis, providing valuable insights into market dynamics.

### 2. **Trading Performance Limitations (Trading Layer)**
The simple regime-based trading strategy (long during bull, flat otherwise) shows limited profitability:
- **1 out of 3 assets** (LTC) shows positive outperformance (+8.53%)
- **2 out of 3 assets** (BTC, ETH) show significant underperformance (-31.55%, -24.80%)
- Regime detection capability does not directly translate to trading profitability
- The simple signal logic may be too simplistic for complex market dynamics

**Conclusion**: While regime detection works, the specific trading rule tested is not robust enough for consistent profitability.

### 3. **Asset-Specific Effectiveness**
The strategy's effectiveness varies significantly by asset:
- **LTC**: Best performance (+8.53% outperformance), suggesting certain market dynamics may be more suitable for HMM-based trading
- **BTC**: Poor performance (-31.55% underperformance) during strong uptrend, suggesting defensive positioning missed significant upside
- **ETH**: Negative returns (-24.80% underperformance), indicating the strategy may not be suitable for all crypto assets

### 4. **Market Condition Performance**
The strategy shows defensive characteristics in adverse regimes:
- **Defensive in Adverse Regimes**: The strategy reduces exposure during unfavorable market conditions by going flat
- **Limited Crash Evidence**: The test period (2024-2025) did not contain significant market crashes, so crash prediction cannot be conclusively validated
- **Better Preservation in Bearish Conditions**: Historical analysis (with look-ahead bias) suggests defensive characteristics, but this was not validated in the rigorous out-of-sample period
- **No Evidence of Robust Crash Alpha**: The available out-of-sample data does not provide evidence of robust crash alpha

**Conclusion**: The strategy appears defensive in adverse regimes, but crash prediction cannot be conclusively proven from the available out-of-sample data.

### 5. **Walk-Forward Robustness Assessment**
Walk-forward validation provides stronger evidence about strategy robustness:
- **Low Success Rate**: Only 17.6% of iterations showed positive alpha across all assets
- **High Variability**: Standard deviation of 24.87% indicates inconsistent performance across different time periods
- **Systematic Underperformance**: Mean alpha of -25.64% across all iterations
- **Conclusion**: The strategy lacks robustness and does not consistently outperform across different market conditions

---

## Thesis Defense Points

### 1. **Scientific Validity**
- **Explicit train/validation/test separation**: Implemented rigorous 60/20/20 split with validation-only hyperparameter optimization
- **Frozen state labeling**: Regime mapping determined from training data only, applied unchanged to test data
- **Proper signal lag**: t-1 regime used for t+1 trading, eliminating same-day bias
- **Walk-forward validation**: Additional robustness testing with rolling windows across 17 iterations
- **Comprehensive metrics**: Separate model quality (log-likelihood, BIC, AIC) and trading performance evaluation
- **Transaction costs**: Realistic cost structure (15 bps + 5 bps slippage) for performance estimation
- **Transparent reporting**: Both positive and negative results reported without selection bias

### 2. **Methodological Strengths**
- **No data leakage**: Hyperparameter optimization occurs only on validation set, final evaluation on untouched test set
- **Realistic assessment**: Mimics real-world trading conditions with proper signal lag and transaction costs
- **Clear signal definition**: Explicit mapping from HMM states to trading positions with configurable strategy logic
- **Benchmark comparison**: Compared against buy & hold, MA crossover, and momentum strategies
- **Systematic artifact saving**: All experiment artifacts (positions, trades, metrics, config) saved for reproducibility

### 3. **Key Findings**
- **Regime detection capability**: HMM successfully identifies market regimes (bull, bear, neutral) as evidenced by model quality metrics
- **Trading performance limitations**: Simple regime-based signals do not consistently outperform buy & hold
- **Walk-forward robustness**: Low success rate (17.6%) and high variability (std 24.87%) indicate lack of robustness
- **Asset-specific results**: Strategy effectiveness varies significantly by asset
- **Benchmark underperformance**: HMM strategy underperforms simple technical benchmarks (MA crossover, momentum)

### 4. **Limitations**
- **Single test period**: Only 1 year of out-of-sample data (2024-2025) tested in single-split evaluation
- **No crash periods**: Test period did not contain significant market crashes, limiting crash hypothesis validation
- **Simple signal logic**: Regime-based signals may be too simplistic for complex market dynamics
- **Limited assets**: Only 3 crypto assets tested (BTC, ETH, LTC)
- **High variability**: Walk-forward testing shows inconsistent performance across different time periods
- **Limited market conditions**: Test period lacked significant volatility events

### 5. **Research Contributions**
- **Rigorous methodology**: Demonstrated importance of explicit train/validation/test separation and frozen state labeling
- **Walk-forward validation**: Implemented robust rolling window evaluation for stronger validation
- **Negative results**: Demonstrated that HMM-based trading strategies are not universally profitable
- **Regime analysis**: Provided insights into market regime characteristics and their relationship to trading performance
- **Benchmark comparison**: Showed that simple technical indicators can outperform complex HMM-based strategies

---

## Recommendations for Future Research

### 1. **Longer Out-of-Sample Periods**
- Test over multiple years to capture different market conditions
- Include bear markets, crash periods, and bull markets in test data
- Use walk-forward validation for more robust testing (already implemented)

### 2. **Enhanced Signal Generation**
- Develop more sophisticated signal generation logic beyond simple regime-based rules
- Incorporate posterior probability thresholds for more nuanced position sizing
- Combine HMM signals with other technical indicators
- Test different regime-to-position mappings (e.g., short positions during bear regimes)

### 3. **Asset-Specific Optimization**
- Optimize HMM parameters for each asset separately
- Consider asset-specific market characteristics
- Test on broader range of assets (stocks, forex, commodities)

### 4. **Regime-Based Risk Management**
- Use regime detection for risk management rather than trading signals
- Adjust position sizes based on regime confidence
- Implement regime-based stop-loss mechanisms

### 5. **Adaptive Models**
- Implement rolling window retraining to adapt to changing market conditions
- Test model stability over time
- Evaluate regime transition dynamics

---

## Final Thesis Conclusion

The rigorous out-of-sample evaluation with explicit train/validation/test separation and walk-forward validation demonstrates that the HMM is effective for regime detection but the simple regime-based trading strategy does not consistently outperform buy & hold. The strategy shows limited profitability in single-split testing (1 out of 3 assets positive outperformance) and poor robustness in walk-forward validation (17.6% success rate, mean alpha -25.64%).

**Key Takeaways:**

1. **Regime Detection Capability**: The HMM successfully identifies market regimes (bull, bear, neutral) as evidenced by model quality metrics (log-likelihood, BIC, AIC). The model captures market structure and provides valuable insights into market dynamics.

2. **Trading Performance Limitations**: The specific trading rule tested (long during bull regimes, flat otherwise) does not consistently translate regime detection into profitable trading. Regime detection capability does not automatically guarantee trading profitability.

3. **Importance of Rigorous Validation**: Proper train/validation/test separation, frozen state labeling, and walk-forward validation are essential for obtaining reliable performance estimates. Single-split results can be misleading.

4. **Lack of Robustness**: Walk-forward validation reveals that the strategy lacks robustness across different market conditions, with high variability and low success rates.

5. **Benchmark Underperformance**: The HMM strategy underperforms simple technical benchmarks (MA crossover, momentum), suggesting that complexity does not necessarily translate to better performance. The momentum strategy significantly outperforms the HMM approach in the tested period.

6. **Defensive Characteristics**: The strategy appears defensive in adverse regimes, but crash prediction cannot be conclusively proven from the available out-of-sample data, which lacked significant market crashes.

**Research Contributions:**

- Demonstrated the importance of explicit train/validation/test separation and frozen state labeling for avoiding look-ahead bias
- Implemented rigorous walk-forward validation for stronger out-of-sample testing
- Provided transparent reporting of both positive and negative results
- Contributed to the understanding of HMM limitations in trading applications
- Showed that simple technical indicators can outperform complex HMM-based strategies
- Separated regime detection capability from trading profitability in analysis

**Academic Position:**

This research positions HMM as an effective tool for regime detection and market structure analysis, but the simple regime-based trading approach tested does not demonstrate consistent profitability or robustness. The thesis clearly separates the forecasting layer (regime detection works) from the trading layer (specific trading rule not robust enough). The negative out-of-sample results are scientifically valuable as they demonstrate the limitations of simple regime-based trading approaches and highlight the importance of rigorous validation methodology. The honest benchmark comparison showing momentum outperforming HMM strengthens the thesis by demonstrating transparency in reporting uncomfortable results.

---

## Appendix: Historical Analysis with Look-Ahead Bias

**⚠️ WARNING: The following analysis was performed on the full dataset with look-ahead bias and is NOT scientifically valid for trading conclusions. This is included only for historical context and to demonstrate the importance of proper train/test split methodology.**

### Historical Market Condition Analysis (Full Sample - Look-Ahead Bias)

**These results suffer from look-ahead bias where the HMM was trained on the entire dataset, including future data. They should NOT be used for trading decisions.**

| Asset | Best Condition | Outperformance | Strategy Sharpe |
|-------|---------------|----------------|-----------------|
| BTC   | Bear Market   | +506.12%       | 0.002           |
| ETH   | Bear Market   | +520.37%       | -0.097          |
| LTC   | Bear Market   | +597.88%       | -0.067          |

**Why These Results Are Misleading:**
- HMM was trained on the entire dataset, including future data
- Regimes were predicted on data the model had already "seen"
- This creates artificially high performance that would not be achievable in real trading
- This demonstrates why proper out-of-sample testing is critical

**Lesson Learned:**
The dramatic outperformance (+500%+) in the historical analysis disappears when proper out-of-sample testing is applied. This highlights the critical importance of avoiding look-ahead bias in trading strategy research.
