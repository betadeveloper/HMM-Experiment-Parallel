#!/usr/bin/env python3
"""
Proper Monthly Return Visualization

This script creates a proper time-series visualization of monthly returns
comparing the HMM strategy against Buy & Hold, showing actual returns over time
rather than a misleading single-period bar chart.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
warnings.simplefilter('ignore')

from src.config import DataConfig
from src.data_loader import fetch_coinbase_candles
from src.features import build_features
from src.models.hmm_model import fit_hmm, label_states_by_mean_return
from src.backtesting.rigorous_backtester import RigorousBacktester, StrategyConfig


def create_proper_monthly_returns_chart(asset_name: str, product_id: str):
    """
    Create a proper monthly return chart showing actual returns over time.
    
    Args:
        asset_name: Name of the asset
        product_id: Coinbase product ID
    """
    print(f"\n📊 Creating proper monthly returns chart for {asset_name}...")
    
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
    
    # Add results columns to df_test for analysis
    df_test['position'] = results.positions
    df_test['strategy_return'] = results.returns
    
    # Calculate monthly returns for both strategies
    df_test['month'] = df_test.index.to_period('M')
    
    # HMM strategy monthly returns (position column from backtester)
    df_test['hmm_strategy_net_return'] = df_test['strategy_return']
    
    hmm_monthly = df_test.groupby('month').agg({
        'hmm_strategy_net_return': lambda x: np.exp(x.sum()) - 1  # Convert log returns to simple returns
    }).reset_index()
    hmm_monthly.columns = ['month', 'hmm_return']
    
    # Buy & Hold monthly returns
    bh_monthly = df_test.groupby('month').agg({
        'log_return': lambda x: np.exp(x.sum()) - 1
    }).reset_index()
    bh_monthly.columns = ['month', 'bh_return']
    
    # Merge
    monthly_returns = pd.merge(hmm_monthly, bh_monthly, on='month')
    monthly_returns['month_str'] = monthly_returns['month'].astype(str)
    
    # Create proper time-series chart
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Monthly Returns Over Time
    x = np.arange(len(monthly_returns))
    width = 0.35
    
    ax1.bar(x - width/2, monthly_returns['bh_return'] * 100, width, 
            label='Buy & Hold', color='steelblue', alpha=0.7)
    ax1.bar(x + width/2, monthly_returns['hmm_return'] * 100, width,
            label='HMM Strategy', color='coral', alpha=0.7)
    
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax1.set_xlabel('Month', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Monthly Return (%)', fontsize=12, fontweight='bold')
    ax1.set_title(f'{asset_name}: Monthly Returns Over Time (Out-of-Sample Period)', 
                  fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    
    # Set x-axis labels to show quarterly dates
    quarterly_ticks = range(0, len(monthly_returns), 3)
    ax1.set_xticks(quarterly_ticks)
    ax1.set_xticklabels([monthly_returns['month_str'][i] for i in quarterly_ticks], 
                        rotation=45, ha='right')
    
    # Plot 2: Cumulative Returns
    monthly_returns['bh_cumulative'] = (1 + monthly_returns['bh_return']).cumprod() - 1
    monthly_returns['hmm_cumulative'] = (1 + monthly_returns['hmm_return']).cumprod() - 1
    
    ax2.plot(x, monthly_returns['bh_cumulative'] * 100, 'o-', 
             label='Buy & Hold', color='steelblue', linewidth=2, markersize=4)
    ax2.plot(x, monthly_returns['hmm_cumulative'] * 100, 's-',
             label='HMM Strategy', color='coral', linewidth=2, markersize=4)
    
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax2.set_xlabel('Month', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Cumulative Return (%)', fontsize=12, fontweight='bold')
    ax2.set_title(f'{asset_name}: Cumulative Returns Over Time (Out-of-Sample Period)', 
                  fontsize=14, fontweight='bold')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    ax2.set_xticks(quarterly_ticks)
    ax2.set_xticklabels([monthly_returns['month_str'][i] for i in quarterly_ticks], 
                        rotation=45, ha='right')
    
    # Add statistics text
    total_bh = monthly_returns['bh_cumulative'].iloc[-1] * 100
    total_hmm = monthly_returns['hmm_cumulative'].iloc[-1] * 100
    
    stats_text = f"""
    Total OOS Return:
    Buy & Hold: {total_bh:.1f}%
    HMM Strategy: {total_hmm:.1f}%
    """
    ax2.text(0.02, 0.02, stats_text, transform=ax2.transAxes,
             fontsize=10, verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    # Save
    output_dir = Path("reports/proper_visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)
    asset_safe_name = asset_name.lower().replace('-', '_')
    output_path = output_dir / f"{asset_safe_name}_proper_monthly_returns.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   → Saved to {output_path}")
    plt.close()
    
    return monthly_returns


def main():
    """Create proper monthly return charts for all assets."""
    print("\n" + "="*70)
    print("📊 CREATING PROPER MONTHLY RETURN VISUALIZATIONS")
    print("="*70)
    
    assets = [
        ('BTC-USD', 'BTC-USD'),
        ('ETH-USD', 'ETH-USD'),
        ('LTC-USD', 'LTC-USD')
    ]
    
    for asset_name, product_id in assets:
        try:
            monthly_returns = create_proper_monthly_returns_chart(asset_name, product_id)
            print(f"   ✅ {asset_name}: {len(monthly_returns)} months analyzed")
        except Exception as e:
            print(f"   ❌ {asset_name}: {e}")
    
    print(f"\n✅ All proper visualizations saved to reports/proper_visualizations/")


if __name__ == "__main__":
    main()