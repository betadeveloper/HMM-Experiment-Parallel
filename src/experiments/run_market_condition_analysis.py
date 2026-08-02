#!/usr/bin/env python3
"""
Market Condition Analysis
Analyzes HMM strategy performance during different market conditions:
- Bull markets
- Bear markets (crashes)
- Volatile periods
- Stable periods
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import matplotlib.pyplot as plt

def load_strategy_data():
    """Load strategy performance data from different sources."""
    # Try to load from trading strategy summary (OOS results)
    strategy_file = 'reports/trading_strategy/strategy_performance_summary.csv'
    if Path(strategy_file).exists():
        df = pd.read_csv(strategy_file)
        print(f"✓ Loaded OOS strategy results from {strategy_file}")
        return df, 'OOS'
    
    # Try to load from optimized strategy (full sample + OOS)
    opt_file = 'reports/optimized_strategy/all_assets_performance_metrics.csv'
    if Path(opt_file).exists():
        df = pd.read_csv(opt_file)
        print(f"✓ Loaded full sample + OOS results from {opt_file}")
        return df, 'mixed'
    
    return None, None

def identify_market_conditions(df, asset):
    """Identify different market conditions based on price data."""
    # Load raw price data
    asset_key = asset.lower().replace('-', '_')
    price_file = f'data/raw/{asset_key}_daily.csv'
    
    if not Path(price_file).exists():
        print(f"   ⚠️ Price data not found for {asset}")
        return None
    
    df_price = pd.read_csv(price_file)
    df_price['date'] = pd.to_datetime(df_price['time'])
    df_price = df_price.set_index('date')
    
    # Calculate returns
    df_price['return'] = df_price['close'].pct_change()
    df_price['rolling_return'] = df_price['close'].pct_change(20)  # 20-day return
    
    # Define market conditions
    conditions = []
    
    # Bull market: positive 20-day returns
    bull = df_price[df_price['rolling_return'] > 0.05].index
    conditions.append(('Bull Market', bull))
    
    # Bear market: negative 20-day returns
    bear = df_price[df_price['rolling_return'] < -0.05].index
    conditions.append(('Bear Market', bear))
    
    # High volatility: high standard deviation
    df_price['volatility'] = df_price['return'].rolling(20).std()
    high_vol = df_price[df_price['volatility'] > df_price['volatility'].quantile(0.75)].index
    conditions.append(('High Volatility', high_vol))
    
    # Low volatility: low standard deviation
    low_vol = df_price[df_price['volatility'] < df_price['volatility'].quantile(0.25)].index
    conditions.append(('Low Volatility', low_vol))
    
    # Crash periods: extreme negative returns (e.g., > -20% in 20 days)
    crash = df_price[df_price['rolling_return'] < -0.20].index
    conditions.append(('Crash Period', crash))
    
    return conditions

def analyze_performance_by_condition(asset, conditions):
    """Analyze strategy performance during different market conditions."""
    # Load processed data with regime labels
    asset_key = asset.lower().replace('-', '_')
    data_file = f'data/processed/{asset_key}_features_states.csv'
    
    if not Path(data_file).exists():
        print(f"   ⚠️ Processed data not found for {asset}")
        return None
    
    df = pd.read_csv(data_file)
    df['date'] = pd.to_datetime(df['time'])
    df = df.set_index('date')
    
    # Calculate strategy returns (simplified - assume regime-based)
    df['strategy_return'] = df['log_return'] * (df['state_label'] == 'High-return (bull-like)').astype(int)
    
    results = []
    
    for condition_name, dates in conditions:
        if len(dates) == 0:
            continue
        
        # Filter data for this condition
        condition_data = df[df.index.isin(dates)]
        
        if len(condition_data) == 0:
            continue
        
        # Calculate metrics
        total_return = condition_data['strategy_return'].sum()
        bh_return = condition_data['log_return'].sum()
        sharpe = condition_data['strategy_return'].mean() / condition_data['strategy_return'].std() if condition_data['strategy_return'].std() > 0 else 0
        bh_sharpe = condition_data['log_return'].mean() / condition_data['log_return'].std() if condition_data['log_return'].std() > 0 else 0
        
        results.append({
            'condition': condition_name,
            'periods': len(dates),
            'strategy_return': total_return,
            'bh_return': bh_return,
            'outperformance': total_return - bh_return,
            'strategy_sharpe': sharpe,
            'bh_sharpe': bh_sharpe
        })
    
    return pd.DataFrame(results)

def main():
    """Main analysis function."""
    print("\n" + "="*70)
    print("📊 MARKET CONDITION ANALYSIS")
    print("="*70)
    
    # Load strategy data
    strategy_df, data_type = load_strategy_data()
    
    if strategy_df is None:
        print("❌ No strategy data found")
        return
    
    print(f"\n📋 Data Type: {data_type}")
    
    if data_type == 'OOS':
        print("\n📊 Out-of-Sample Performance Summary:")
        print(strategy_df.to_string(index=False))
    
    # Analyze each asset
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    
    all_results = {}
    
    for asset in assets:
        print(f"\n{'='*70}")
        print(f"📈 ANALYZING {asset}")
        print(f"{'='*70}")
        
        # Identify market conditions
        conditions = identify_market_conditions(None, asset)
        
        if conditions is None:
            continue
        
        print(f"\n📊 Market Conditions Identified:")
        for name, dates in conditions:
            print(f"   {name}: {len(dates)} periods")
        
        # Analyze performance by condition
        condition_results = analyze_performance_by_condition(asset, conditions)
        
        if condition_results is not None:
            all_results[asset] = condition_results
            print(f"\n📊 Performance by Condition:")
            print(condition_results.to_string(index=False))
    
    # Save results
    output_dir = "reports/market_conditions"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for asset, df in all_results.items():
        asset_key = asset.lower().replace('-', '_')
        df.to_csv(f"{output_dir}/{asset_key}_market_conditions.csv", index=False)
        print(f"\n   → Saved to {output_dir}/{asset_key}_market_conditions.csv")
    
    # Generate summary
    print(f"\n{'='*70}")
    print("📊 SUMMARY: WHEN DOES HMM STRATEGY PERFORM BEST?")
    print(f"{'='*70}")
    
    for asset, df in all_results.items():
        print(f"\n{asset}:")
        if len(df) > 0:
            best_condition = df.loc[df['outperformance'].idxmax()]
            print(f"   Best condition: {best_condition['condition']}")
            print(f"   Outperformance: {best_condition['outperformance']:.2%}")
            print(f"   Strategy Sharpe: {best_condition['strategy_sharpe']:.3f}")
            print(f"   BH Sharpe: {best_condition['bh_sharpe']:.3f}")
    
    print("\n✅ ANALYSIS COMPLETE")

if __name__ == "__main__":
    main()
