#!/usr/bin/env python3
"""
Walk-Forward Validation for Robustness Testing
Tests the strategy across multiple rolling time windows
Addresses the gap of single time period testing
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

from src.config import DataConfig, HMMConfig
from src.data_loader import fetch_coinbase_candles
from src.features import build_features
from src.models.hmm_model import fit_hmm, label_states_by_mean_return
from src.advanced_strategy import SignalGenerator, StrategyBacktester

def walk_forward_validation(df_feat, X, n_windows=5, n_states=None, cov_type='full', transaction_cost=0.002):  # Data-driven: n_states determined by BIC
    """
    Perform walk-forward validation with rolling windows.
    
    METHODOLOGICAL NOTE: Data-driven state count selection
    - If n_states is None: Use BIC minimization to select optimal state count (1-6 range) for each window
    - If n_states is specified: Use the specified state count for all windows
    - Interpretation: States mapped to bull/neutral/bear regimes based on mean returns
    
    Args:
        df_feat: DataFrame with features
        X: Feature matrix
        n_windows: Number of rolling windows
        n_states: Number of HMM states (None for data-driven selection per window)
        cov_type: Covariance type
        transaction_cost: Transaction cost per trade
    
    Returns:
        DataFrame with walk-forward results
    n_samples = len(X)
    window_size = n_samples // n_windows
    
    results = []
    
    for i in range(n_windows):
        print(f"\n🔄 Window {i+1}/{n_windows}...")
        
        # Define train/test split for this window
        train_end = min((i + 1) * window_size, n_samples)
        test_start = train_end
        test_end = min((i + 2) * window_size, n_samples)
        
        if test_end - test_start < 100:  # Skip if test set too small
            continue
        
        X_train = X[:train_end]
        X_test = X[test_start:test_end]
        df_train = df_feat.iloc[:train_end]
        df_test = df_feat.iloc[test_start:test_end]
        
        print(f"   Train: {len(X_train)} samples, Test: {len(X_test)} samples")
        
        try:
            # Train HMM (data-driven state selection if n_states is None)
            if n_states is None:
                # Data-driven selection: Use BIC minimization to find optimal state count
                from src.models.hmm_model import optimize_hmm_parallel
                print(f"   → Data-driven state count selection (1-6 range)")
                model, results_opt, _ = optimize_hmm_parallel(
                    X_train,
                    n_states_range=[1, 2, 3, 4, 5, 6],
                    cov_types=[cov_type],
                    n_restarts=3,
                    n_iter=300,
                    n_jobs=4
                )
                window_n_states = model.n_components
                print(f"   → Selected n_states={window_n_states} based on BIC minimization")
            else:
                # Use specified state count
                model = fit_hmm(
                    X_train,
                    n_states=n_states,
                    covariance_type=cov_type,
                    n_iter=300,
                    random_state=42
                )
                window_n_states = n_states
            
            # Generate regime labels for test set
            hidden_states = model.predict(X_test)
            df_test_copy = df_test.copy()
            df_test_copy["state"] = hidden_states
            
            state_labels, state_means, state_order = label_states_by_mean_return(model)
            df_test_copy["state_label"] = df_test_copy["state"].map(state_labels)
            
            # Generate signals
            df_signals = SignalGenerator.regime_based_signals(df_test_copy, state_col='state_label', lookback=1)
            
            # Backtest
            backtester = StrategyBacktester(
                df_signals,
                signal_col='signal',
                return_col='log_return',
                transaction_cost=transaction_cost
            )
            df_results = backtester.run()
            
            # Calculate metrics
            total_return = df_results['strategy_return'].sum()
            bh_return = df_results['log_return'].sum()
            alpha = total_return - bh_return
            
            strategy_sharpe = df_results['strategy_return'].mean() / df_results['strategy_return'].std() * np.sqrt(252) if df_results['strategy_return'].std() > 0 else 0
            bh_sharpe = df_results['log_return'].mean() / df_results['log_return'].std() * np.sqrt(252) if df_results['log_return'].std() > 0 else 0
            
            # Max drawdown
            cumulative = (1 + df_results['strategy_return']).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            max_dd = drawdown.min()
            
            result = {
                'window': i + 1,
                'train_start': 0,
                'train_end': train_end,
                'test_start': test_start,
                'test_end': test_end,
                'total_return': total_return * 100,
                'bh_return': bh_return * 100,
                'alpha': alpha * 100,
                'strategy_sharpe': strategy_sharpe,
                'bh_sharpe': bh_sharpe,
                'max_drawdown': max_dd * 100,
                'n_samples': len(X_test)
            }
            
            results.append(result)
            
            print(f"   ✓ Return: {total_return*100:.2f}%, Alpha: {alpha*100:.2f}%, Sharpe: {strategy_sharpe:.3f}")
            
        except Exception as e:
            print(f"   ✗ Error: {e}")
            continue
    
    return pd.DataFrame(results)

def test_walk_forward_for_asset(asset_name, product_id):
    """
    Test walk-forward validation for a single asset.
    
    Args:
        asset_name: Name of the asset
        product_id: Product ID for Coinbase API
    
    Returns:
        DataFrame with walk-forward results
    """
    print(f"\n{'='*70}")
    print(f"🔄 WALK-FORWARD VALIDATION: {asset_name}")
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
    
    # Perform walk-forward validation
    results_df = walk_forward_validation(df_feat, X, n_windows=5, n_states=None, cov_type='full')  # Data-driven: BIC selection
    
    if not results_df.empty:
        # Calculate aggregate statistics
        print(f"\n📊 WALK-FORWARD STATISTICS:")
        print(f"   Average Return: {results_df['total_return'].mean():.2f}%")
        print(f"   Average Alpha: {results_df['alpha'].mean():.2f}%")
        print(f"   Average Sharpe: {results_df['strategy_sharpe'].mean():.3f}")
        print(f"   Average Max DD: {results_df['max_drawdown'].mean():.2f}%")
        print(f"   Positive Windows: {(results_df['alpha'] > 0).sum()}/{len(results_df)}")
    
    return results_df

def plot_walk_forward_analysis(results_df, asset_name, output_dir):
    """Plot walk-forward analysis."""
    if results_df.empty:
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Walk-Forward Validation: {asset_name}', fontsize=16, fontweight='bold')
    
    # Return by window
    colors = ['green' if x > 0 else 'red' for x in results_df['total_return']]
    axes[0, 0].bar(results_df['window'], results_df['total_return'], color=colors, alpha=0.7)
    axes[0, 0].axhline(y=0, color='black', linestyle='-', linewidth=1)
    axes[0, 0].set_xlabel('Window', fontsize=12)
    axes[0, 0].set_ylabel('Total Return (%)', fontsize=12)
    axes[0, 0].set_title('Return by Window', fontsize=13, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    
    # Alpha by window
    colors = ['green' if x > 0 else 'red' for x in results_df['alpha']]
    axes[0, 1].bar(results_df['window'], results_df['alpha'], color=colors, alpha=0.7)
    axes[0, 1].axhline(y=0, color='black', linestyle='-', linewidth=1)
    axes[0, 1].set_xlabel('Window', fontsize=12)
    axes[0, 1].set_ylabel('Alpha (%)', fontsize=12)
    axes[0, 1].set_title('Alpha vs Buy & Hold by Window', fontsize=13, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Sharpe ratio by window
    axes[1, 0].plot(results_df['window'], results_df['strategy_sharpe'], 'o-', linewidth=2, markersize=8, color='purple', label='Strategy')
    axes[1, 0].plot(results_df['window'], results_df['bh_sharpe'], 'o--', linewidth=2, markersize=8, color='gray', label='B&H')
    axes[1, 0].axhline(y=0, color='black', linestyle='-', linewidth=1)
    axes[1, 0].set_xlabel('Window', fontsize=12)
    axes[1, 0].set_ylabel('Sharpe Ratio', fontsize=12)
    axes[1, 0].set_title('Risk-Adjusted Performance by Window', fontsize=13, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Max drawdown by window
    axes[1, 1].bar(results_df['window'], results_df['max_drawdown'], color='red', alpha=0.7)
    axes[1, 1].set_xlabel('Window', fontsize=12)
    axes[1, 1].set_ylabel('Max Drawdown (%)', fontsize=12)
    axes[1, 1].set_title('Risk Management by Window', fontsize=13, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = f"{output_dir}/{asset_name.lower().replace('-', '_')}_walk_forward_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   → Saved to {output_path}")
    plt.close()

def main():
    """Run walk-forward validation for all assets."""
    print("\n" + "="*70)
    print("🔄 WALK-FORWARD VALIDATION")
    print("="*70)
    
    assets = [
        ('BTC-USD', 'BTC-USD'),
        ('ETH-USD', 'ETH-USD'),
        ('LTC-USD', 'LTC-USD')
    ]
    
    all_results = {}
    output_dir = "reports/walk_forward_validation"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for asset_name, product_id in assets:
        results_df = test_walk_forward_for_asset(asset_name, product_id)
        
        if not results_df.empty:
            all_results[asset_name] = results_df
            plot_walk_forward_analysis(results_df, asset_name, output_dir)
            
            # Save results
            csv_path = f"{output_dir}/{asset_name.lower().replace('-', '_')}_walk_forward_results.csv"
            results_df.to_csv(csv_path, index=False)
            print(f"   → Saved to {csv_path}")
    
    # Create summary table
    print("\n" + "="*70)
    print("📊 SUMMARY TABLE")
    print("="*70)
    
    for asset_name, df in all_results.items():
        print(f"\n{asset_name}:")
        print(df.to_string(index=False))
    
    print("\n✅ WALK-FORWARD VALIDATION COMPLETE")

if __name__ == "__main__":
    main()
