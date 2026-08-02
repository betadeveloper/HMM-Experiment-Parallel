#!/usr/bin/env python3
"""
Complexity-Performance Analysis for HMM Trading Strategy
Tests different model complexities (2-6 states) and evaluates trading performance
Addresses the gap between forecasting accuracy and trading profitability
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
    
    Args:
        asset_name: Name of the asset (e.g., 'BTC-USD')
        product_id: Product ID for Coinbase API
        complexities: List of n_states to test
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
            
            # Calculate metrics
            log_likelihood = model.score(X_train)
            n_params = n_states * (n_states - 1) + n_states * len(feature_cols) + n_states - 1
            bic = 2 * n_params * np.log(train_size) - 2 * log_likelihood
            
            # Generate regime labels
            hidden_states = model.predict(X)
            df_feat["state"] = hidden_states
            state_labels, state_means, state_order = label_states_by_mean_return(model)
            df_feat["state_label"] = df_feat["state"].map(state_labels)
            
            # Count regimes
            regime_counts = df_feat["state_label"].value_counts()
            bull_pct = regime_counts.get("High-return (bull-like)", 0) / len(df_feat) * 100
            
            # Generate signals
            df_signals = SignalGenerator.regime_based_signals(df_feat, state_col='state_label', lookback=1)
            buy_signals = (df_signals['signal'] == 1).sum()
            buy_pct = buy_signals / len(df_signals) * 100
            
            # Backtest
            backtester = StrategyBacktester(
                df_signals,
                signal_col='signal',
                return_col='log_return',
                transaction_cost=0.002
            )
            df_results = backtester.run()
            
            # Calculate metrics
            total_return = df_results['strategy_return'].sum()
            bh_return = df_results['log_return'].sum()
            alpha = total_return - bh_return
            
            # Sharpe ratio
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
                'buy_signal_pct': buy_pct,
                'total_return': total_return * 100,
                'bh_return': bh_return * 100,
                'alpha': alpha * 100,
                'strategy_sharpe': strategy_sharpe,
                'bh_sharpe': bh_sharpe,
                'max_drawdown': max_dd * 100,
                'trades': trades
            }
            
            results.append(result)
            
            print(f"   ✓ BIC: {bic:.1f}")
            print(f"   ✓ Bull regime: {bull_pct:.1f}%")
            print(f"   ✓ Buy signals: {buy_pct:.1f}%")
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
    
    # Buy signal percentage
    axes[0, 1].bar(results_df['n_states'], results_df['buy_signal_pct'], color='steelblue', alpha=0.7)
    axes[0, 1].set_xlabel('Number of States', fontsize=12)
    axes[0, 1].set_ylabel('Buy Signal %', fontsize=12)
    axes[0, 1].set_title('Trading Signal Generation', fontsize=13, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    
    # Alpha vs n_states
    colors = ['green' if x > 0 else 'red' for x in results_df['alpha']]
    axes[0, 2].bar(results_df['n_states'], results_df['alpha'], color=colors, alpha=0.7)
    axes[0, 2].axhline(y=0, color='black', linestyle='--', linewidth=1)
    axes[0, 2].set_xlabel('Number of States', fontsize=12)
    axes[0, 2].set_ylabel('Alpha (%)', fontsize=12)
    axes[0, 2].set_title('Trading Performance (Alpha)', fontsize=13, fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3, axis='y')
    
    # Sharpe ratio
    axes[1, 0].plot(results_df['n_states'], results_df['strategy_sharpe'], 'o-', linewidth=2, markersize=8, color='purple')
    axes[1, 0].plot(results_df['n_states'], results_df['bh_sharpe'], 'o--', linewidth=2, markersize=8, color='gray', label='Buy & Hold')
    axes[1, 0].set_xlabel('Number of States', fontsize=12)
    axes[1, 0].set_ylabel('Sharpe Ratio', fontsize=12)
    axes[1, 0].set_title('Risk-Adjusted Performance', fontsize=13, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Max drawdown
    axes[1, 1].plot(results_df['n_states'], results_df['max_drawdown'], 'o-', linewidth=2, markersize=8, color='red')
    axes[1, 1].set_xlabel('Number of States', fontsize=12)
    axes[1, 1].set_ylabel('Max Drawdown (%)', fontsize=12)
    axes[1, 1].set_title('Risk Management', fontsize=13, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    # Number of trades
    axes[1, 2].bar(results_df['n_states'], results_df['trades'], color='orange', alpha=0.7)
    axes[1, 2].set_xlabel('Number of States', fontsize=12)
    axes[1, 2].set_ylabel('Number of Trades', fontsize=12)
    axes[1, 2].set_title('Trading Frequency', fontsize=13, fontweight='bold')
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
    
    complexities = [2, 3, 4, 5, 6]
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
