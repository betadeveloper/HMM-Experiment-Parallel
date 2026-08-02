#!/usr/bin/env python3
"""
Statistical Significance Testing for Trading Strategy
Uses bootstrap testing and t-tests to determine if strategy alpha is statistically significant
Addresses the gap of no significance testing for trading results
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from src.config import DataConfig, HMMConfig
from src.data_loader import fetch_coinbase_candles
from src.features import build_features
from src.models.hmm_model import fit_hmm, label_states_by_mean_return
from src.backtesting.rigorous_backtester import RigorousBacktester, StrategyConfig

def bootstrap_strategy_returns(df_signals, n_bootstrap=1000, random_state=42):
    """
    Bootstrap strategy returns to get confidence intervals.
    
    Args:
        df_signals: DataFrame with strategy returns
        n_bootstrap: Number of bootstrap iterations
        random_state: Random seed for reproducibility
    
    Returns:
        Dictionary with bootstrap statistics
    """
    np.random.seed(random_state)
    
    strategy_returns = df_signals['strategy_return'].values
    bh_returns = df_signals['log_return'].values
    alphas = strategy_returns - bh_returns
    
    # Bootstrap alpha
    bootstrap_alphas = []
    bootstrap_sharpe = []
    
    for _ in range(n_bootstrap):
        # Resample with replacement
        indices = np.random.choice(len(alphas), size=len(alphas), replace=True)
        sample_alpha = alphas[indices]
        sample_strategy = strategy_returns[indices]
        
        bootstrap_alphas.append(sample_alpha.mean())
        
        # Calculate Sharpe for this sample
        if sample_strategy.std() > 0 and not np.isnan(sample_strategy.mean()) and not np.isnan(sample_strategy.std()):
            sharpe = sample_strategy.mean() / sample_strategy.std() * np.sqrt(252)
            if not np.isnan(sharpe) and not np.isinf(sharpe):
                bootstrap_sharpe.append(sharpe)
    
    bootstrap_alphas = np.array(bootstrap_alphas)
    bootstrap_sharpe = np.array(bootstrap_sharpe) if len(bootstrap_sharpe) > 0 else np.array([0.0])
    
    # Calculate statistics
    alpha_mean = bootstrap_alphas.mean()
    alpha_std = bootstrap_alphas.std()
    alpha_ci_lower = np.percentile(bootstrap_alphas, 2.5)
    alpha_ci_upper = np.percentile(bootstrap_alphas, 97.5)
    
    # T-test for alpha
    t_stat, p_value = stats.ttest_1samp(alphas, 0)
    
    # Sharpe statistics
    sharpe_mean = bootstrap_sharpe.mean()
    sharpe_ci_lower = np.percentile(bootstrap_sharpe, 2.5)
    sharpe_ci_upper = np.percentile(bootstrap_sharpe, 97.5)
    
    return {
        'alpha_mean': alpha_mean,
        'alpha_std': alpha_std,
        'alpha_ci_lower': alpha_ci_lower,
        'alpha_ci_upper': alpha_ci_upper,
        'alpha_t_stat': t_stat,
        'alpha_p_value': p_value,
        'sharpe_mean': sharpe_mean,
        'sharpe_ci_lower': sharpe_ci_lower,
        'sharpe_ci_upper': sharpe_ci_upper,
        'bootstrap_alphas': bootstrap_alphas,
        'bootstrap_sharpe': bootstrap_sharpe
    }

def test_significance_for_asset(asset_name, product_id, n_states=4, cov_type='full'):
    """
    Test statistical significance for a single asset.
    
    Args:
        asset_name: Name of the asset
        product_id: Product ID for Coinbase API
        n_states: Number of HMM states
        cov_type: Covariance type
    
    Returns:
        Dictionary with significance test results
    """
    print(f"\n{'='*70}")
    print(f"🧪 STATISTICAL SIGNIFICANCE TESTING: {asset_name}")
    print(f"{'='*70}")
    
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
    
    # Train HMM
    train_size = int(0.8 * len(X))
    X_train = X[:train_size]
    
    model = fit_hmm(
        X_train,
        n_states=n_states,
        covariance_type=cov_type,
        n_iter=300,
        random_state=42
    )
    
    # Generate regime labels
    hidden_states = model.predict(X)
    df_feat["state"] = hidden_states
    state_labels, state_means, state_order = label_states_by_mean_return(model)
    df_feat["state_label"] = df_feat["state"].map(state_labels)
    
    # Use rigorous backtesting approach
    strategy_config = StrategyConfig(
        bull_position=1.0,
        neutral_position=0.0,
        bear_position=0.0,
        bull_threshold=0.6,
        bear_threshold=0.6,
        use_posterior=False,
        transaction_cost_bps=15.0,
        slippage_bps=5.0
    )
    
    backtester = RigorousBacktester(strategy_config)
    df_feat = backtester.generate_signals(df_feat, state_col='state')
    backtest_results = backtester.run_backtest(df_feat)
    
    # Calculate basic metrics from rigorous backtest results
    total_return = backtest_results.returns.sum()
    bh_return = backtest_results.benchmark_returns.sum()
    alpha = total_return - bh_return
    
    strategy_sharpe = backtest_results.returns.mean() / backtest_results.returns.std() * np.sqrt(252) if backtest_results.returns.std() > 0 else 0
    bh_sharpe = backtest_results.benchmark_returns.mean() / backtest_results.benchmark_returns.std() * np.sqrt(252) if backtest_results.benchmark_returns.std() > 0 else 0
    
    # Prepare returns for bootstrap analysis
    df_results = pd.DataFrame({
        'strategy_return': backtest_results.returns,
        'log_return': backtest_results.benchmark_returns
    })
    
    # Bootstrap testing
    print("\n🔬 Running bootstrap analysis (1000 iterations)...")
    bootstrap_results = bootstrap_strategy_returns(df_results, n_bootstrap=1000)
    
    # Print results
    print(f"\n📊 TRADING PERFORMANCE:")
    print(f"   Strategy Return: {total_return*100:.2f}%")
    print(f"   Buy & Hold Return: {bh_return*100:.2f}%")
    print(f"   Alpha: {alpha*100:.2f}%")
    print(f"   Strategy Sharpe: {strategy_sharpe:.3f}")
    print(f"   B&H Sharpe: {bh_sharpe:.3f}")
    
    print(f"\n🧪 STATISTICAL SIGNIFICANCE:")
    print(f"   Alpha Mean: {bootstrap_results['alpha_mean']*100:.4f}%")
    print(f"   Alpha 95% CI: [{bootstrap_results['alpha_ci_lower']*100:.4f}%, {bootstrap_results['alpha_ci_upper']*100:.4f}%]")
    print(f"   Alpha t-statistic: {bootstrap_results['alpha_t_stat']:.4f}")
    print(f"   Alpha p-value: {bootstrap_results['alpha_p_value']:.4f}")
    print(f"   Sharpe Mean: {bootstrap_results['sharpe_mean']:.4f}")
    print(f"   Sharpe 95% CI: [{bootstrap_results['sharpe_ci_lower']:.4f}, {bootstrap_results['sharpe_ci_upper']:.4f}]")
    
    # Interpret significance
    alpha_significant = bootstrap_results['alpha_p_value'] < 0.05
    print(f"\n   {'✓' if alpha_significant else '✗'} Alpha is {'statistically significant' if alpha_significant else 'NOT statistically significant'} at 5% level")
    
    return {
        'asset': asset_name,
        'total_return': total_return * 100,
        'bh_return': bh_return * 100,
        'alpha': alpha * 100,
        'strategy_sharpe': strategy_sharpe,
        'bh_sharpe': bh_sharpe,
        'alpha_mean': bootstrap_results['alpha_mean'] * 100,
        'alpha_ci_lower': bootstrap_results['alpha_ci_lower'] * 100,
        'alpha_ci_upper': bootstrap_results['alpha_ci_upper'] * 100,
        'alpha_t_stat': bootstrap_results['alpha_t_stat'],
        'alpha_p_value': bootstrap_results['alpha_p_value'],
        'sharpe_mean': bootstrap_results['sharpe_mean'],
        'sharpe_ci_lower': bootstrap_results['sharpe_ci_lower'],
        'sharpe_ci_upper': bootstrap_results['sharpe_ci_upper'],
        'alpha_significant': alpha_significant,
        'bootstrap_alphas': bootstrap_results['bootstrap_alphas'],
        'bootstrap_sharpe': bootstrap_results['bootstrap_sharpe']
    }

def plot_significance_analysis(results, asset_name, output_dir):
    """Plot statistical significance analysis."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f'Statistical Significance Analysis: {asset_name}', fontsize=16, fontweight='bold')
    
    # Bootstrap alpha distribution
    axes[0].hist(results['bootstrap_alphas'] * 100, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
    axes[0].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Alpha')
    axes[0].axvline(x=results['alpha_mean'], color='green', linestyle='-', linewidth=2, label=f'Mean: {results["alpha_mean"]:.4f}%')
    axes[0].axvline(x=results['alpha_ci_lower'], color='orange', linestyle=':', linewidth=2, label=f'95% CI')
    axes[0].axvline(x=results['alpha_ci_upper'], color='orange', linestyle=':', linewidth=2)
    axes[0].set_xlabel('Alpha (%)', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Bootstrap Alpha Distribution', fontsize=13, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Bootstrap Sharpe distribution
    axes[1].hist(results['bootstrap_sharpe'], bins=50, alpha=0.7, color='purple', edgecolor='black')
    axes[1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Sharpe')
    axes[1].axvline(x=results['sharpe_mean'], color='green', linestyle='-', linewidth=2, label=f'Mean: {results["sharpe_mean"]:.4f}')
    axes[1].axvline(x=results['sharpe_ci_lower'], color='orange', linestyle=':', linewidth=2, label=f'95% CI')
    axes[1].axvline(x=results['sharpe_ci_upper'], color='orange', linestyle=':', linewidth=2)
    axes[1].set_xlabel('Sharpe Ratio', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Bootstrap Sharpe Distribution', fontsize=13, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Performance comparison with error bars
    metrics = ['Strategy\nReturn', 'B&H\nReturn', 'Alpha']
    values = [results['total_return'], results['bh_return'], results['alpha']]
    errors = [0, 0, (results['alpha_ci_upper'] - results['alpha_ci_lower']) / 2]
    
    colors = ['blue' if results['alpha_significant'] else 'red' if i == 2 else 'gray' for i in range(len(metrics))]
    bars = axes[2].bar(metrics, values, yerr=errors, color=colors, alpha=0.7, capsize=10)
    axes[2].axhline(y=0, color='black', linestyle='-', linewidth=1)
    axes[2].set_ylabel('Return (%)', fontsize=12)
    axes[2].set_title('Returns and Alpha Significance', fontsize=13, fontweight='bold')
    axes[2].grid(True, alpha=0.3, axis='y')
    
    # Add explicit confidence interval annotation for alpha
    ci_text = f'95% CI:\n[{results["alpha_ci_lower"]:.2f}%,\n{results["alpha_ci_upper"]:.2f}%]\n\np={results["alpha_p_value"]:.4f}\n{"Significant" if results["alpha_significant"] else "Not Significant"}'
    axes[2].text(2, values[2] + errors[2] + 10, ci_text, 
                 ha='center', va='bottom', fontsize=9, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.5))
    
    plt.tight_layout()
    output_path = f"{output_dir}/{asset_name.lower().replace('-', '_')}_significance_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   → Saved to {output_path}")
    plt.close()

def main():
    """Run statistical significance testing for all assets."""
    print("\n" + "="*70)
    print("🧪 STATISTICAL SIGNIFICANCE TESTING")
    print("="*70)
    
    assets = [
        ('BTC-USD', 'BTC-USD'),
        ('ETH-USD', 'ETH-USD'),
        ('LTC-USD', 'LTC-USD')
    ]
    
    n_states = 4  # Based on complexity analysis
    cov_type = 'full'
    
    all_results = []
    output_dir = "reports/statistical_significance"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for asset_name, product_id in assets:
        results = test_significance_for_asset(asset_name, product_id, n_states, cov_type)
        all_results.append(results)
        plot_significance_analysis(results, asset_name, output_dir)
    
    # Create summary table
    print("\n" + "="*70)
    print("📊 SUMMARY TABLE")
    print("="*70)
    
    summary_df = pd.DataFrame([{
        'Asset': r['asset'],
        'Strategy_Return': r['total_return'],
        'B&H_Return': r['bh_return'],
        'Alpha': r['alpha'],
        'Alpha_CI_Lower': r['alpha_ci_lower'],
        'Alpha_CI_Upper': r['alpha_ci_upper'],
        'Alpha_t_stat': r['alpha_t_stat'],
        'Alpha_p_value': r['alpha_p_value'],
        'Alpha_Significant': r['alpha_significant'],
        'Strategy_Sharpe': r['strategy_sharpe'],
        'Sharpe_Mean': r['sharpe_mean'],
        'Sharpe_CI_Lower': r['sharpe_ci_lower'],
        'Sharpe_CI_Upper': r['sharpe_ci_upper']
    } for r in all_results])
    
    print(summary_df.to_string(index=False))
    
    # Save summary
    summary_path = f"{output_dir}/all_assets_significance_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\n   → Saved to {summary_path}")
    
    print("\n✅ STATISTICAL SIGNIFICANCE TESTING COMPLETE")

if __name__ == "__main__":
    main()
