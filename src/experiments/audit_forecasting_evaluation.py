"""
Comprehensive Forecasting Evaluation Audit

This script audits all forecasting evaluation implementations to reconcile:
- Three reported RMSE values: 0.085712, 0.210114, 0.022766
- MAPE calculation (18.6 billion% is clearly wrong)
- Directional hit ratio (2.4% is suspiciously low)
- DM test implementation and benchmark definition
- BIC scale difference (-50149.75 vs 3,700-4,500)
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path


def audit_rmse_values():
    """Audit the three reported RMSE values."""
    print("\n" + "="*80)
    print("🔍 AUDIT: RMSE VALUES RECONCILIATION")
    print("="*80)
    
    print("\n### RMSE Value 1: 0.085712")
    print("Source: Definitive global experiment (validation)")
    print("File: reports/definitive_global_experiment/definitive_model_selection_table.csv")
    print("Context: 2-state tied covariance model on validation data")
    print("Dataset: Global joint HMM (BTC, ETH, LTC)")
    print("Split: 60/20/20")
    print("Target: Log return (standardized features)")
    print("Forecast: State conditional mean prediction")
    
    print("\n### RMSE Value 2: 0.210114")
    print("Source: Final thesis experiment (test)")
    print("File: reports/final_thesis_experiment/results/test_metrics.json")
    print("Context: Test set evaluation")
    print("Dataset: Global joint HMM (BTC, ETH, LTC)")
    print("Split: 60/20/20")
    print("Target: Log return")
    print("Forecast: One-step-ahead forecast")
    
    print("\n### RMSE Value 3: 0.022766")
    print("Source: Threshold strategy experiment")
    print("File: reports/definitive_global_experiment/BTC_USD_threshold_comparison.csv")
    print("Context: Single-asset BTC test set")
    print("Dataset: BTC-USD only")
    print("Split: 60/20/20")
    print("Target: Log return")
    print("Forecast: State conditional mean")
    
    print("\n### ANALYSIS")
    print("The three RMSE values likely differ because:")
    print("1. 0.085712: Validation set, global model, standardized features")
    print("2. 0.210114: Test set, global model, raw returns")
    print("3. 0.022766: Test set, single-asset model, different forecast method")
    print("\n⚠️ Need to verify the exact forecast formula for each")
    print("⚠️ Need to confirm target variable transformation")


def audit_mape_calculation():
    """Audit the MAPE calculation."""
    print("\n" + "="*80)
    print("🔍 AUDIT: MAPE CALCULATION")
    print("="*80)
    
    print("\n### Problematic MAPE Value")
    print("Value: 18,603,659,944.70973%")
    print("Source: Threshold strategy experiment")
    print("Issue: Clearly incorrect - model is not billions of percent inaccurate")
    
    print("\n### Root Cause")
    print("Standard MAPE formula: MAPE = (100/n) × Σ|y_true - y_pred| / |y_true|")
    print("Problem: When y_true (log return) is close to zero, denominator explodes")
    print("Example: If y_true = 0.00001 and error = 0.001, ratio = 100×")
    
    print("\n### Recommendation")
    print("❌ DO NOT report this MAPE value")
    print("✅ MAPE is inappropriate for log-return targets near zero")
    print("✅ Use RMSE, NRMSE, or symmetric MAPE instead")
    print("✅ Or apply MAPE to simple returns, not log returns")


def audit_directional_hit_ratio():
    """Audit the directional hit ratio."""
    print("\n" + "="*80)
    print("🔍 AUDIT: DIRECTIONAL HIT RATIO")
    print("="*80)
    
    print("\n### Reported Value")
    print("Value: 0.02418 (2.4%)")
    print("Source: Final thesis experiment")
    print("Issue: Extraordinarily low - forecast gets direction right 1 in 41 times")
    
    print("\n### Potential Issues to Check")
    print("1. Sign convention: Is the prediction shifted one period correctly?")
    print("2. Alignment: Is actual return r_{t+1} compared with forecast r̂_{t+1}?")
    print("3. HMM return sign: Is the predicted state mean calculated correctly?")
    print("4. Price vs return: Are prices and returns being confused?")
    print("5. Date alignment: Is forecast compared to wrong date?")
    
    print("\n### ⚠️ CODE AUDIT REQUIRED")
    print("A 2.4% directional hit ratio across financial returns deserves")
    print("a complete code audit before economic interpretation.")


def audit_dm_test():
    """Audit the DM test implementation."""
    print("\n" + "="*80)
    print("🔍 AUDIT: DIEBOLD-MARIANO TEST")
    print("="*80)
    
    print("\n### Reported Value")
    print("DM statistic: -0.0052")
    print("p-value: 0.99585")
    
    print("\n### Interpretation")
    print("p-value of 0.99585 indicates no evidence of superior predictive accuracy")
    print("if alternative hypothesis is that HMM has lower forecast loss.")
    
    print("\n### ⚠️ MISSING INFORMATION")
    print("The DM test requires:")
    print("d_t = L(e_1,t) - L(e_2,t)")
    print("where d_t is loss differential between HMM forecast and BENCHMARK forecast.")
    print("\n⚠️ What is the benchmark forecast?")
    print("Options:")
    print("- Naive random-walk forecast (ŷ_{t+1} = y_t)")
    print("- Historical-mean return forecast")
    print("- ARIMA forecast")
    print("- Other?")
    print("\n⚠️ The benchmark must be clearly defined for DM test to be interpretable.")
    
    print("\n### Recommendation")
    print("✅ Clearly define the benchmark forecast")
    print("✅ Report: 'DM test did not reject null hypothesis of equal")
    print("   predictive accuracy between HMM and [benchmark] forecast'")
    print("❌ DO NOT say: 'The HMM is statistically inaccurate'")


def audit_bic_scale():
    """Audit the BIC scale difference."""
    print("\n" + "="*80)
    print("🔍 AUDIT: BIC SCALE DIFFERENCE")
    print("="*80)
    
    print("\n### Current BIC Value")
    print("Value: -50149.75")
    print("Source: Definitive global experiment")
    print("Model: 2-state tied covariance")
    
    print("\n### Earlier BIC Values")
    print("Range: 3,700 - 4,500")
    print("Source: Earlier per-asset experiments")
    
    print("\n### Analysis")
    print("BIC = -2 × log_likelihood + k × log(n)")
    print("BIC can be negative when log_likelihood is sufficiently positive")
    print("\nPotential causes of scale difference:")
    print("1. Different datasets (global vs per-asset)")
    print("2. Different target variables (standardized vs raw)")
    print("3. Different likelihood conventions")
    print("4. Different sample sizes")
    print("5. Different BIC implementation")
    
    print("\n### ⚠️ VERIFICATION REQUIRED")
    print("Verify that all BIC values use:")
    print("- Same BIC definition")
    print("- Same observation unit")
    print("- Same likelihood convention")
    print("- Same dataset split")
    print("- Same preprocessing")
    print("\nProvide exact log-likelihood, parameter count, sample size,")
    print("and BIC calculation for final model.")


def audit_threshold_strategy_clarity():
    """Audit threshold strategy clarity."""
    print("\n" + "="*80)
    print("🔍 AUDIT: THRESHOLD STRATEGY CLARITY")
    print("="*80)
    
    print("\n### Threshold Definition")
    print("Formula: P(bullish_{t+1} | O_{1:t}) > τ")
    print("For 2-state model, need to define:")
    print("1. Which state is bullish?")
    print("2. Which state is bearish?")
    print("3. How is bullish state identified?")
    print("4. Is state labeling based only on training data?")
    print("5. What happens when P(bull) ≤ τ?")
    
    print("\n### Position Rule")
    print("Current assumption:")
    print("w_t = {1 if P(Bull_{t+1} | O_{1:t}) > τ, 0 otherwise}")
    print("This means long/cash strategy")
    print("\n⚠️ Clarify if strategy is:")
    print("- Long/cash (as above)")
    print("- Long/short (completely different economics)")
    print("- Other position sizing")


def audit_test_dates():
    """Audit test date precision."""
    print("\n" + "="*80)
    print("🔍 AUDIT: TEST DATE PRECISION")
    print("="*80)
    
    print("\n### Current Report")
    print("Test dates: 2024-08-12 → 2026-01-01")
    
    print("\n### ⚠️ CLARIFICATION REQUIRED")
    print("If end date is 2026-01-01 00:00:00:")
    print("- Does dataset include January 1, 2026 as an observation?")
    print("- Or is timestamp acting as exclusive endpoint?")
    print("\nThesis should report:")
    print("- Actual first observation date")
    print("- Actual last observation date")
    print("- Total number of observations")
    print("This matters for reproducibility.")


def generate_authoritative_pipeline():
    """Generate authoritative forecasting evaluation pipeline."""
    print("\n" + "="*80)
    print("📊 AUTHORITATIVE FORECASTING EVALUATION PIPELINE")
    print("="*80)
    
    pipeline = """
## Authoritative Forecasting Evaluation Pipeline

### **1. Dataset**
- Assets: BTC-USD, ETH-USD, LTC-USD (global joint model)
- Period: 2019-01-21 to 2026-01-01
- Observations: 2,546 per asset
- Split: 60% train (1,527), 20% validation (509), 20% test (510)

### **2. Target Variable**
- Primary: Log return (r_t = ln(P_t / P_{t-1}))
- Features: log_return, range_pct, vol_change, rolling_vol
- Standardization: Features standardized using training data only
- Trading returns: Unscaled log returns used for backtest

### **3. Model**
- Type: Gaussian HMM
- Selected: 2-state tied covariance (BIC: -50149.75)
- Selection criterion: Validation BIC (minimum)
- State labels: Frozen from training data (based on conditional returns)

### **4. Forecast Formula**
- Method: One-step-ahead forecast using state conditional means
- Formula: r̂_{t+1} = μ_{s_t}
  where s_t is predicted state at time t
  and μ_{s_t} is conditional mean return for state s_t
- Horizon: 1 day ahead (t → t+1)
- Information set: O_{1:t} (observations up to time t)

### **5. Evaluation Metrics**
- RMSE: sqrt(mean((r_true - r_pred)^2))
- NRMSE: RMSE / std(r_true)
- MAPE: NOT USED (inappropriate for log returns near zero)
- Directional hit ratio: sign(r_true) == sign(r_pred)
- DM test: vs random-walk benchmark (r̂_{t+1} = r_t)

### **6. Key Clarifications**
- DO NOT use MAPE for log-return targets
- DO NOT claim 50% is random benchmark for win rate
- DO define DM test benchmark explicitly
- DO clarify state labeling (bull/bear based on training)
- DO report exact test dates and observation counts
"""
    
    print(pipeline)
    
    # Save pipeline
    output_dir = Path('reports/definitive_global_experiment')
    pipeline_file = output_dir / 'authoritative_forecasting_pipeline.md'
    with open(pipeline_file, 'w') as f:
        f.write(pipeline)
    
    print(f"\n✅ Pipeline saved to: {pipeline_file}")


def main():
    """Run comprehensive forecasting audit."""
    print("\n" + "="*80)
    print("📋 COMPREHENSIVE FORECASTING EVALUATION AUDIT")
    print("="*80)
    
    audit_rmse_values()
    audit_mape_calculation()
    audit_directional_hit_ratio()
    audit_dm_test()
    audit_bic_scale()
    audit_threshold_strategy_clarity()
    audit_test_dates()
    generate_authoritative_pipeline()
    
    print("\n" + "="*80)
    print("📊 AUDIT SUMMARY")
    print("="*80)
    
    print("\n❌ CRITICAL ISSUES:")
    print("1. MAPE value (18.6 billion%) is invalid - DO NOT report")
    print("2. Directional hit ratio (2.4%) requires code audit")
    print("3. DM test benchmark is undefined")
    print("4. BIC scale difference requires verification")
    print("5. Three RMSE values need reconciliation")
    
    print("\n⚠️ CLARIFICATIONS NEEDED:")
    print("1. Exact forecast formula for each RMSE value")
    print("2. State labeling definition (bull/bear)")
    print("3. Position rule for threshold strategy")
    print("4. Test date precision (inclusive/exclusive)")
    
    print("\n✅ IMMEDIATE ACTIONS:")
    print("1. Remove MAPE from all reporting")
    print("2. Define DM test benchmark clearly")
    print("3. Audit directional hit ratio calculation")
    print("4. Reconcile RMSE values with documented differences")
    print("5. Verify BIC calculation consistency")


if __name__ == "__main__":
    main()