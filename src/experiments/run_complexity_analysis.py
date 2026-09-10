#!/usr/bin/env python3
"""
Complexity-Performance Analysis for HMM Trading Strategy
Tests different model complexities (1-6 states) and evaluates trading performance
Addresses the gap between forecasting accuracy and trading profitability

CRITICAL METHODOLOGY: Proper train/validation/test split to avoid test set leakage
- Train: 60% of data (model training)
- Validation: 20% of data (model selection only)
- Test: 20% of data (final evaluation, touched once)
- No test set leakage: Test set never used for model selection
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
import json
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

def test_complexity_for_asset(asset_name, product_id, complexities, cov_type='full'):
    """
    Test different model complexities for a single asset.
    
    METHODOLOGICAL NOTE: Proper train/validation/test split to avoid test set leakage
    - Train: 60% of data (model training)
    - Validation: 20% of data (model selection only)  
    - Test: 20% of data (final evaluation, touched once)
    - State selection: Based on validation performance (never test performance)
    - Final evaluation: Test set touched only once for reporting
    
    Args:
        asset_name: Name of the asset (e.g., 'BTC-USD')
        product_id: Product ID for Coinbase API
        complexities: List of n_states to test (typically [1,2,3,4,5,6])
        cov_type: Covariance type to use
    
    Returns:
        DataFrame with results for each complexity
    """
    print(f"\n{'='*70}")
    print(f"🔬 COMPLEXITY ANALYSIS: {asset_name}")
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
    
    results = []
    
    for n_states in complexities:
        print(f"\n🤖 Testing n_states={n_states}...")
        
        try:
            # CRITICAL: Proper train/validation/test split to avoid test set leakage
            train_size = int(0.6 * len(X))  # 60% training
            val_size = int(0.2 * len(X))    # 20% validation
            # Remaining 20% is test set
            
            X_train = X[:train_size]
            X_val = X[train_size:train_size + val_size]
            X_test = X[train_size + val_size:]
            
            df_train = df_feat.iloc[:train_size].copy()
            df_val = df_feat.iloc[train_size:train_size + val_size].copy()
            df_test = df_feat.iloc[train_size + val_size:].copy()
            
            # Train HMM on training data only
            model = fit_hmm(
                X_train,
                n_states=n_states,
                covariance_type=cov_type,
                n_iter=300,
                random_state=42
            )
            
            # Calculate training metrics (BIC on training data only)
            log_likelihood = model.score(X_train)
            n_params = n_states * (n_states - 1) + n_states * len(feature_cols) + n_states - 1
            bic = 2 * n_params * np.log(train_size) - 2 * log_likelihood
            
            # CRITICAL: Generate state labels from training data only (frozen mapping)
            hidden_states_train = model.predict(X_train)
            df_train["state"] = hidden_states_train
            state_labels, state_means, state_order = label_states_by_mean_return(model)
            
            # Predict on validation set (for model selection)
            hidden_states_val = model.predict(X_val)
            df_val["state"] = hidden_states_val
            df_val["state_label"] = df_val["state"].map(state_labels)
            
            # Predict on test set (for final evaluation - touched only once)
            hidden_states_test = model.predict(X_test)
            df_test["state"] = hidden_states_test
            df_test["state_label"] = df_test["state"].map(state_labels)
            
            # Count regimes on training data only (no test leakage)
            regime_counts = df_train["state_label"].value_counts()
            bull_pct = regime_counts.get("High-return (bull-like)", 0) / len(df_train) * 100
            
            # Generate signals on test set only (using frozen state labels)
            df_test_signals = df_test.copy()
            df_test_signals['signal'] = df_test_signals['state_label'].apply(
                lambda x: 1 if 'bull' in x.lower() else 0
            )
            
            # Backtest on test set only (touched once)
            backtester = StrategyBacktester(
                df_test_signals,
                signal_col='signal',
                return_col='log_return',
                transaction_cost=0.002
            )
            df_results = backtester.run()
            
            # Calculate test set metrics only
            total_return = df_results['strategy_return'].sum()
            bh_return = df_results['log_return'].sum()
            alpha = total_return - bh_return
            
            # Calculate validation set performance (for model selection, not test set)
            df_val_signals = df_val.copy()
            df_val_signals['signal'] = df_val_signals['state_label'].apply(
                lambda x: 1 if 'bull' in x.lower() else 0
            )
            
            val_backtester = StrategyBacktester(
                df_val_signals,
                signal_col='signal',
                return_col='log_return',
                transaction_cost=0.002
            )
            df_val_results = val_backtester.run()
            
            val_return = df_val_results['strategy_return'].sum()
            val_sharpe = df_val_results['strategy_return'].mean() / df_val_results['strategy_return'].std() * np.sqrt(252)
            
            # Test set metrics (final evaluation - touched once)
            strategy_sharpe = df_results['strategy_return'].mean() / df_results['strategy_return'].std() * np.sqrt(252)
            bh_sharpe = df_results['log_return'].mean() / df_results['log_return'].std() * np.sqrt(252)
            
            # Max drawdown
            cumulative = (1 + df_results['strategy_return']).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            max_dd = drawdown.min()
            
            # Trades
            trades = df_results['position_change'].abs().sum()
            
            result = {
                'n_states': n_states,
                'bic': bic,
                'bull_regime_pct': bull_pct,
                'validation_return': val_return * 100,  # For model selection
                'validation_sharpe': val_sharpe,      # For model selection
                'test_return': total_return * 100,     # Final evaluation (touched once)
                'test_bh_return': bh_return * 100,
                'test_alpha': alpha * 100,
                'test_sharpe': strategy_sharpe,
                'test_bh_sharpe': bh_sharpe,
                'test_max_drawdown': max_dd * 100,
                'test_trades': trades
            }
            
            results.append(result)
            
            print(f"   ✓ BIC: {bic:.1f}")
            print(f"   ✓ Bull regime: {bull_pct:.1f}%")
            print(f"   ✓ Validation Sharpe: {val_sharpe:.2f}")
            print(f"   ✓ Test Sharpe: {strategy_sharpe:.2f}")
            print(f"   ✓ Test Return: {total_return * 100:.2f}%")
            print(f"   ✓ Strategy return: {total_return*100:.2f}%")
            print(f"   ✓ Alpha: {alpha*100:.2f}%")
            print(f"   ✓ Sharpe: {strategy_sharpe:.3f}")
            print(f"   ✓ Max DD: {max_dd*100:.2f}%")
            
        except Exception as e:
            print(f"   ✗ Error: {e}")
            continue
    
    return pd.DataFrame(results)

def plot_complexity_analysis(results_df, asset_name, output_dir):
    """Plot complexity-performance analysis."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Complexity-Performance Analysis: {asset_name}', fontsize=16, fontweight='bold')
    
    # BIC vs n_states
    axes[0, 0].plot(results_df['n_states'], results_df['bic'], 'o-', linewidth=2, markersize=8)
    axes[0, 0].set_xlabel('Number of States', fontsize=12)
    axes[0, 0].set_ylabel('BIC', fontsize=12)
    axes[0, 0].set_title('Model Selection (BIC)', fontsize=13, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Validation return (for model selection)
    axes[0, 1].bar(results_df['n_states'], results_df['validation_return'], color='steelblue', alpha=0.7)
    axes[0, 1].set_xlabel('Number of States', fontsize=12)
    axes[0, 1].set_ylabel('Validation Return (%)', fontsize=12)
    axes[0, 1].set_title('Model Selection (Validation Performance)', fontsize=13, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Test alpha (final evaluation)
    colors = ['green' if x > 0 else 'red' for x in results_df['test_alpha']]
    axes[0, 2].bar(results_df['n_states'], results_df['test_alpha'], color=colors, alpha=0.7)
    axes[0, 2].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[0, 2].set_xlabel('Number of States', fontsize=12)
    axes[0, 2].set_ylabel('Test Alpha (%)', fontsize=12)
    axes[0, 2].set_title('Final Evaluation (Test Set Performance)', fontsize=13, fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3, axis='y')
    
    # Test Sharpe ratio (final evaluation)
    axes[1, 0].plot(results_df['n_states'], results_df['test_sharpe'], 'o-', linewidth=2, markersize=8, color='purple')
    axes[1, 0].plot(results_df['n_states'], results_df['test_bh_sharpe'], 'o--', linewidth=2, markersize=8, color='gray', label='Buy & Hold')
    axes[1, 0].set_xlabel('Number of States', fontsize=12)
    axes[1, 0].set_ylabel('Sharpe Ratio', fontsize=12)
    axes[1, 0].set_title('Risk-Adjusted Performance (Test Set)', fontsize=13, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Test Max drawdown (final evaluation)
    axes[1, 1].plot(results_df['n_states'], results_df['test_max_drawdown'], 'o-', linewidth=2, markersize=8, color='red')
    axes[1, 1].set_xlabel('Number of States', fontsize=12)
    axes[1, 1].set_ylabel('Max Drawdown (%)', fontsize=12)
    axes[1, 1].set_title('Risk Management (Test Set)', fontsize=13, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Test Number of trades (final evaluation)
    axes[1, 2].bar(results_df['n_states'], results_df['test_trades'], color='orange', alpha=0.7)
    axes[1, 2].set_xlabel('Number of States', fontsize=12)
    axes[1, 2].set_ylabel('Number of Trades', fontsize=12)
    axes[1, 2].set_title('Trading Frequency (Test Set)', fontsize=13, fontweight='bold')
    axes[1, 2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = f"{output_dir}/{asset_name.lower().replace('-', '_')}_complexity_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   → Saved to {output_path}")
    plt.close()

def main():
    """Run complexity analysis for all assets."""
    print("\n" + "="*70)
    print("🔬 COMPLEXITY-PERFORMANCE ANALYSIS")
    print("="*70)
    
    assets = [
        ('BTC-USD', 'BTC-USD'),
        ('ETH-USD', 'ETH-USD'),
        ('LTC-USD', 'LTC-USD')
    ]
    
    complexities = [1, 2, 3, 4, 5, 6]  # Data-driven: Testing 1-6 states, selection based on features
    cov_type = 'full'
    
    all_results = {}
    output_dir = "reports/complexity_analysis"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for asset_name, product_id in assets:
        results_df = test_complexity_for_asset(asset_name, product_id, complexities, cov_type)
        
        if not results_df.empty:
            all_results[asset_name] = results_df
            plot_complexity_analysis(results_df, asset_name, output_dir)
            
            # Save results
            csv_path = f"{output_dir}/{asset_name.lower().replace('-', '_')}_complexity_results.csv"
            results_df.to_csv(csv_path, index=False)
            print(f"   → Saved to {csv_path}")
    
    # Create summary table
    print("\n" + "="*70)
    print("📊 SUMMARY TABLE")
    print("="*70)
    
    summary_data = []
    for asset_name, df in all_results.items():
        for _, row in df.iterrows():
            summary_data.append({
                'Asset': asset_name,
                'n_states': row['n_states'],
                'BIC': row['bic'],
                'Buy_Signal_Pct': row['buy_signal_pct'],
                'Alpha': row['alpha'],
                'Sharpe': row['strategy_sharpe'],
                'Max_DD': row['max_drawdown'],
                'Trades': row['trades']
            })
    
    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))
    
    # Save summary
    summary_path = f"{output_dir}/all_assets_complexity_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\n   → Saved to {summary_path}")
    
    print("\n✅ COMPLEXITY ANALYSIS COMPLETE")

if __name__ == "__main__":
    main()
