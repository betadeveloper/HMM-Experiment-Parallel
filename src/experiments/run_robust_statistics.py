#!/usr/bin/env python3
"""
Robust Statistical Testing for Trading Strategy Evaluation

This script applies robust statistical methods to evaluate trading strategy significance,
accounting for autocorrelation, heteroskedasticity, non-normality, and fat tails in financial returns.

Methods used:
- Block bootstrap for Sharpe ratio significance
- Newey-West HAC standard errors
- Permutation tests
- Comparison with simple t-test (to show the difference)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.simplefilter('ignore')

from src.config import DataConfig
from src.data_loader import fetch_coinbase_candles
from src.features import build_features
from src.models.hmm_model import fit_hmm, label_states_by_mean_return
from src.backtesting.rigorous_backtester import RigorousBacktester, StrategyConfig
from src.statistics.robust_statistics import (
    BlockBootstrap,
    NeweyWestHAC,
    PermutationTest,
    robust_statistical_analysis
)


def robust_testing_for_asset(asset_name: str, product_id: str):
    """
    Apply robust statistical testing to a single asset.
    
    Args:
        asset_name: Name of the asset
        product_id: Coinbase product ID
    """
    print(f"\n{'='*80}")
    print(f"🧪 ROBUST STATISTICAL TESTING: {asset_name}")
    print(f"{'='*80}")
    
    # Load data
    data_cfg = DataConfig(
        product_id=product_id,
        start_iso="2019-01-01T00:00:00Z",
        end_iso="2026-01-01T00:00:00Z",
        granularity=86400,
        vol_window=20
    )
    
    candles = fetch_coinbase_candles(
        product_id=data_cfg.product_id,
        start_iso=data_cfg.start_iso,
        end_iso=data_cfg.end_iso,
        granularity=data_cfg.granularity
    )
    
    df_feat, X, feature_cols, scaler = build_features(candles, vol_window=data_cfg.vol_window)
    
    # Train HMM on training data only (proper OOS methodology)
    train_size = int(0.8 * len(X))
    X_train = X[:train_size]
    X_test = X[train_size:]
    df_train = df_feat.iloc[:train_size].copy()
    df_test = df_feat.iloc[train_size:].copy()
    
    # Fit HMM
    model = fit_hmm(X_train, n_states=4, covariance_type='full', n_iter=300, random_state=42)
    
    # Get state labels from training data only
    state_labels, state_means, state_order = label_states_by_mean_return(model)
    
    # Predict states on test data
    hidden_states_test = model.predict(X_test)
    df_test['state'] = hidden_states_test
    df_test['state_label'] = df_test['state'].map(state_labels)
    
    # Run backtest with proper methodology
    strategy_config = StrategyConfig(
        bull_position=1.0,
        neutral_position=0.0,
        bear_position=0.0,
        transaction_cost_bps=15.0,
        slippage_bps=5.0
    )
    
    backtester = RigorousBacktester(strategy_config)
    df_test = backtester.generate_signals(df_test, state_col='state', state_labels=state_labels)
    results = backtester.run_backtest(df_test, 'log_return')
    
    # Extract returns for statistical testing
    strategy_returns = results.returns
    benchmark_returns = df_test['log_return'].values  # Buy & hold
    
    print(f"\n📊 Basic Statistics:")
    print(f"   Strategy mean return: {np.mean(strategy_returns):.6f}")
    print(f"   Strategy std return: {np.std(strategy_returns):.6f}")
    print(f"   Benchmark mean return: {np.mean(benchmark_returns):.6f}")
    print(f"   Benchmark std return: {np.std(benchmark_returns):.6f}")
    print(f"   Number of observations: {len(strategy_returns)}")
    
    # Simple t-test (for comparison - NOT appropriate for financial returns)
    from scipy import stats
    t_stat, t_pvalue = stats.ttest_1samp(strategy_returns, 0)
    print(f"\n⚠️  Simple t-test (NOT appropriate for financial returns):")
    print(f"   t-statistic: {t_stat:.4f}")
    print(f"   p-value: {t_pvalue:.4f}")
    print(f"   Significant: {t_pvalue < 0.05}")
    print(f"   NOTE: This test assumes normality and independence - INVALID for financial returns")
    
    # Robust statistical analysis
    print(f"\n{'='*80}")
    print(f"🔬 ROBUST STATISTICAL ANALYSIS")
    print(f"{'='*80}")
    
    robust_results = robust_statistical_analysis(
        strategy_returns,
        benchmark_returns,
        n_bootstrap=1000,
        block_length=20
    )
    
    # Block Bootstrap Results
    print(f"\n📊 Block Bootstrap (Stationary, block_length=20):")
    bb = robust_results['block_bootstrap']
    print(f"   Observed Sharpe: {bb['observed_sharpe']:.4f}")
    print(f"   Bootstrap mean Sharpe: {bb['bootstrap_mean']:.4f}")
    print(f"   Bootstrap std Sharpe: {bb['bootstrap_std']:.4f}")
    print(f"   95% CI: [{bb['confidence_interval'][0]:.4f}, {bb['confidence_interval'][1]:.4f}]")
    print(f"   p-value: {bb['p_value']:.4f}")
    print(f"   Significant: {bb['significant']}")
    print(f"   Interpretation: Sharpe ratio is {'significantly different from zero' if bb['significant'] else 'not significantly different from zero'}")
    
    # Newey-West HAC Results
    print(f"\n📊 Newey-West HAC Standard Errors:")
    nw = robust_results['newey_west']
    print(f"   Mean return: {nw['mean_return']:.6f}")
    print(f"   HAC std error: {nw['hac_std_error']:.6f}")
    print(f"   t-statistic: {nw['t_statistic']:.4f}")
    print(f"   p-value: {nw['p_value']:.4f}")
    print(f"   Significant: {nw['significant']}")
    print(f"   Max lags: {nw['max_lags']}")
    print(f"   Interpretation: Mean return is {'significantly different from zero' if nw['significant'] else 'not significantly different from zero'}")
    
    # Permutation Test Results
    if 'permutation' in robust_results:
        print(f"\n📊 Permutation Test (Strategy vs Benchmark):")
        pt = robust_results['permutation']
        print(f"   Observed difference: {pt['observed_difference']:.6f}")
        print(f"   Permutation mean difference: {pt['permutation_mean']:.6f}")
        print(f"   Permutation std difference: {pt['permutation_std']:.6f}")
        print(f"   p-value: {pt['p_value']:.4f}")
        print(f"   Significant: {pt['significant']}")
        print(f"   Interpretation: Strategy performance is {'significantly different from benchmark' if pt['significant'] else 'not significantly different from benchmark'}")
    
    # Additional diagnostics
    print(f"\n{'='*80}")
    print(f"🔍 RETURN DISTRIBUTION DIAGNOSTICS")
    print(f"{'='*80}")
    
    # Normality test
    from scipy import stats
    stat, p_normal = stats.jarque_bera(strategy_returns)
    print(f"\n   Jarque-Bera normality test:")
    print(f"   Statistic: {stat:.4f}")
    print(f"   p-value: {p_normal:.4f}")
    print(f"   Normal: {p_normal > 0.05}")
    print(f"   Interpretation: Returns are {'normal' if p_normal > 0.05 else 'NOT normal (fat tails)'}")
    
    # Autocorrelation test
    from statsmodels.tsa.stattools import acf
    autocorr = acf(strategy_returns, nlags=5, fft=True)
    print(f"\n   Autocorrelation (lags 1-5):")
    for i, ac in enumerate(autocorr[1:6], 1):
        print(f"   Lag {i}: {ac:.4f}")
    
    # Heteroskedasticity test (simplified)
    print(f"\n   Volatility clustering (rolling std):")
    rolling_std = pd.Series(strategy_returns).rolling(20).std()
    rolling_std = rolling_std.dropna()
    if len(rolling_std) > 0 and rolling_std.min() > 0:
        std_ratio = rolling_std.max() / rolling_std.min()
        print(f"   Max/Min rolling std ratio: {std_ratio:.2f}")
        print(f"   Interpretation: {'High volatility clustering' if std_ratio > 2 else 'Low volatility clustering'}")
    else:
        print(f"   Insufficient data for volatility clustering analysis")
    
    return robust_results


def main():
    """Run robust statistical testing for all assets."""
    print("\n" + "="*80)
    print("🧪 ROBUST STATISTICAL TESTING FOR TRADING STRATEGIES")
    print("="*80)
    print("\nNote: Financial returns have autocorrelation, heteroskedasticity,")
    print("non-normality, and fat tails. Simple t-tests are inappropriate.")
    print("This script uses robust methods: block bootstrap, Newey-West HAC,")
    print("and permutation tests.")
    
    assets = [
        ('BTC-USD', 'BTC-USD'),
        ('ETH-USD', 'ETH-USD'),
        ('LTC-USD', 'LTC-USD')
    ]
    
    all_results = {}
    
    for asset_name, product_id in assets:
        try:
            results = robust_testing_for_asset(asset_name, product_id)
            all_results[asset_name] = results
        except Exception as e:
            print(f"   ❌ {asset_name}: {e}")
            all_results[asset_name] = {'error': str(e)}
    
    # Save results
    output_dir = Path("reports/robust_statistics")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    import json
    def convert_types(obj):
        if isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(item) for item in obj]
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        else:
            return str(obj)
    
    all_results_clean = convert_types(all_results)
    with open(output_dir / "robust_statistics_results.json", 'w') as f:
        json.dump(all_results_clean, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"✅ ROBUST STATISTICAL TESTING COMPLETE")
    print(f"{'='*80}")
    print(f"   → Results saved to {output_dir}")
    print(f"\n📋 SUMMARY:")
    for asset_name, results in all_results.items():
        if 'error' not in results:
            bb = results['block_bootstrap']
            nw = results['newey_west']
            print(f"\n{asset_name}:")
            print(f"   Block Bootstrap Sharpe p-value: {bb['p_value']:.4f} ({'Significant' if bb['significant'] else 'Not significant'})")
            print(f"   Newey-West HAC p-value: {nw['p_value']:.4f} ({'Significant' if nw['significant'] else 'Not significant'})")
        else:
            print(f"\n{asset_name}: ERROR - {results['error']}")


if __name__ == "__main__":
    main()