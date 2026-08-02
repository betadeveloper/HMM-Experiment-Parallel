#!/usr/bin/env python3
"""
Benchmark Strategies Comparison
Compares HMM strategy against MA crossover and momentum strategies
Addresses the gap of limited benchmark comparison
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

from src.config import DataConfig
from src.data_loader import fetch_coinbase_candles
from src.features import build_features
from src.advanced_strategy import StrategyBacktester

def generate_ma_crossover_signals(df, fast_period=10, slow_period=30):
    """
    Generate MA crossover signals.
    
    Args:
        df: DataFrame with close prices
        fast_period: Fast MA period
        slow_period: Slow MA period
    
    Returns:
        DataFrame with signals
    """
    df = df.copy()
    
    # Calculate MAs
    df['ma_fast'] = df['close'].rolling(window=fast_period).mean()
    df['ma_slow'] = df['close'].rolling(window=slow_period).mean()
    
    # Generate signals
    df['ma_cross_up'] = (df['ma_fast'] > df['ma_slow']) & (df['ma_fast'].shift(1) <= df['ma_slow'].shift(1))
    df['ma_cross_down'] = (df['ma_fast'] < df['ma_slow']) & (df['ma_fast'].shift(1) >= df['ma_slow'].shift(1))
    
    # Signal: 1 when fast MA above slow MA, 0 otherwise
    df['signal'] = (df['ma_fast'] > df['ma_slow']).astype(int)
    
    return df

def generate_momentum_signals(df, period=20, threshold=0.02):
    """
    Generate momentum signals.
    
    Args:
        df: DataFrame with close prices
        period: Lookback period for momentum
        threshold: Minimum return threshold for signal
    
    Returns:
        DataFrame with signals
    """
    df = df.copy()
    
    # Calculate momentum
    df['momentum'] = df['close'].pct_change(period)
    
    # Generate signals
    df['signal'] = (df['momentum'] > threshold).astype(int)
    
    return df

def generate_random_signals(df, signal_prob=0.5):
    """
    Generate random signals as baseline.
    
    Args:
        df: DataFrame
        signal_prob: Probability of buy signal
    
    Returns:
        DataFrame with signals
    """
    df = df.copy()
    np.random.seed(42)
    df['signal'] = np.random.binomial(1, signal_prob, len(df))
    return df

def backtest_strategy(df_signals, strategy_name, transaction_cost=0.0015, slippage=0.0005):
    """
    Backtest a strategy.
    
    Args:
        df_signals: DataFrame with signals and returns
        strategy_name: Name of strategy
        transaction_cost: Transaction cost (15 bps default)
        slippage: Slippage cost (5 bps default)
    
    Returns:
        Dictionary with performance metrics
    """
    # Calculate log returns
    df_signals['log_return'] = np.log(df_signals['close'] / df_signals['close'].shift(1))
    
    # Backtest
    backtester = StrategyBacktester(
        df_signals,
        signal_col='signal',
        return_col='log_return',
        transaction_cost=transaction_cost,
        slippage=slippage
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
    
    # Trades (count signal changes)
    if 'position' in df_results.columns:
        trades = df_results['position'].diff().abs().sum()
    else:
        trades = df_signals['signal'].diff().abs().sum()
    
    return {
        'strategy': strategy_name,
        'total_return': total_return * 100,
        'bh_return': bh_return * 100,
        'alpha': alpha * 100,
        'strategy_sharpe': strategy_sharpe,
        'bh_sharpe': bh_sharpe,
        'max_drawdown': max_dd * 100,
        'trades': trades
    }

def test_benchmarks_for_asset(asset_name, product_id):
    """
    Test benchmark strategies for a single asset using out-of-sample test data.
    
    Args:
        asset_name: Name of the asset
        product_id: Product ID for Coinbase API
    
    Returns:
        DataFrame with benchmark results
    """
    print(f"\n{'='*70}")
    print(f"📊 BENCHMARK STRATEGIES: {asset_name}")
    print(f"{'='*70}")
    print(f"⚠️  Using out-of-sample test data (last 20%) to match HMM methodology")
    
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
    
    df = candles.copy()
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    
    # Use same train/test split as HMM strategy (80/20)
    train_size = int(0.8 * len(df))
    df_test = df.iloc[train_size:].copy()
    
    print(f"   Training data: {train_size} observations (80%)")
    print(f"   Test data: {len(df_test)} observations (20%)")
    
    results = []
    
    # MA Crossover (10/30)
    print("\n📈 Testing MA Crossover (10/30) on test data...")
    df_ma = generate_ma_crossover_signals(df_test, fast_period=10, slow_period=30)
    result = backtest_strategy(df_ma, 'MA Crossover (10/30)')
    results.append(result)
    print(f"   Return: {result['total_return']:.2f}%, Alpha: {result['alpha']:.2f}%, Sharpe: {result['strategy_sharpe']:.3f}")
    
    # MA Crossover (20/50)
    print("\n📈 Testing MA Crossover (20/50) on test data...")
    df_ma = generate_ma_crossover_signals(df_test, fast_period=20, slow_period=50)
    result = backtest_strategy(df_ma, 'MA Crossover (20/50)')
    results.append(result)
    print(f"   Return: {result['total_return']:.2f}%, Alpha: {result['alpha']:.2f}%, Sharpe: {result['strategy_sharpe']:.3f}")
    
    # Momentum (20 days, 2% threshold)
    print("\n📈 Testing Momentum (20 days, 2% threshold) on test data...")
    df_mom = generate_momentum_signals(df_test, period=20, threshold=0.02)
    result = backtest_strategy(df_mom, 'Momentum (20d, 2%)')
    results.append(result)
    print(f"   Return: {result['total_return']:.2f}%, Alpha: {result['alpha']:.2f}%, Sharpe: {result['strategy_sharpe']:.3f}")
    
    # Random Strategy
    print("\n📈 Testing Random Strategy on test data...")
    df_rand = generate_random_signals(df_test, signal_prob=0.5)
    result = backtest_strategy(df_rand, 'Random (50%)')
    results.append(result)
    print(f"   Return: {result['total_return']:.2f}%, Alpha: {result['alpha']:.2f}%, Sharpe: {result['strategy_sharpe']:.3f}")
    
    return pd.DataFrame(results)

def plot_benchmark_comparison(results_df, asset_name, hmm_results, output_dir):
    """Plot benchmark comparison."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Benchmark Strategy Comparison: {asset_name}', fontsize=16, fontweight='bold')
    
    # Add HMM results
    all_results = results_df.copy()
    hmm_row = {
        'strategy': 'HMM (4-state)',
        'total_return': hmm_results['total_return'],
        'bh_return': hmm_results['bh_return'],
        'alpha': hmm_results['alpha'],
        'strategy_sharpe': hmm_results['strategy_sharpe'],
        'bh_sharpe': hmm_results['bh_sharpe'],
        'max_drawdown': hmm_results['max_drawdown'],
        'trades': hmm_results['trades']
    }
    all_results = pd.concat([all_results, pd.DataFrame([hmm_row])], ignore_index=True)
    
    # Total return comparison
    colors = ['green' if x > 0 else 'red' for x in all_results['total_return']]
    axes[0, 0].barh(all_results['strategy'], all_results['total_return'], color=colors, alpha=0.7)
    axes[0, 0].axvline(x=0, color='black', linestyle='-', linewidth=1)
    axes[0, 0].set_xlabel('Total Return (%)', fontsize=12)
    axes[0, 0].set_title('Total Return Comparison', fontsize=13, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, axis='x')
    
    # Alpha comparison
    colors = ['green' if x > 0 else 'red' for x in all_results['alpha']]
    axes[0, 1].barh(all_results['strategy'], all_results['alpha'], color=colors, alpha=0.7)
    axes[0, 1].axvline(x=0, color='black', linestyle='-', linewidth=1)
    axes[0, 1].set_xlabel('Alpha (%)', fontsize=12)
    axes[0, 1].set_title('Alpha vs Buy & Hold', fontsize=13, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='x')
    
    # Sharpe ratio comparison
    axes[1, 0].barh(all_results['strategy'], all_results['strategy_sharpe'], color='purple', alpha=0.7)
    axes[1, 0].axvline(x=0, color='black', linestyle='-', linewidth=1)
    axes[1, 0].set_xlabel('Sharpe Ratio', fontsize=12)
    axes[1, 0].set_title('Risk-Adjusted Performance', fontsize=13, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    
    # Max drawdown comparison
    axes[1, 1].barh(all_results['strategy'], all_results['max_drawdown'], color='red', alpha=0.7)
    axes[1, 1].set_xlabel('Max Drawdown (%)', fontsize=12)
    axes[1, 1].set_title('Risk Management', fontsize=13, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    output_path = f"{output_dir}/{asset_name.lower().replace('-', '_')}_benchmark_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   → Saved to {output_path}")
    plt.close()

def load_hmm_results(asset_name):
    """Load HMM strategy results from previous analysis."""
    # Load from complexity analysis results
    complexity_file = f"reports/complexity_analysis/{asset_name.lower().replace('-', '_')}_complexity_results.csv"
    if Path(complexity_file).exists():
        df = pd.read_csv(complexity_file)
        # Get 4-state results
        row = df[df['n_states'] == 4].iloc[0]
        return {
            'total_return': row['total_return'],
            'bh_return': row['bh_return'],
            'alpha': row['alpha'],
            'strategy_sharpe': row['strategy_sharpe'],
            'bh_sharpe': row['bh_sharpe'],
            'max_drawdown': row['max_drawdown'],
            'trades': row['trades']
        }
    return None

def main():
    """Run benchmark comparison for all assets."""
    print("\n" + "="*70)
    print("📊 BENCHMARK STRATEGIES COMPARISON")
    print("="*70)
    
    assets = [
        ('BTC-USD', 'BTC-USD'),
        ('ETH-USD', 'ETH-USD'),
        ('LTC-USD', 'LTC-USD')
    ]
    
    all_results = {}
    output_dir = "reports/benchmark_comparison"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for asset_name, product_id in assets:
        results_df = test_benchmarks_for_asset(asset_name, product_id)
        hmm_results = load_hmm_results(asset_name)
        
        if hmm_results:
            plot_benchmark_comparison(results_df, asset_name, hmm_results, output_dir)
        
        all_results[asset_name] = results_df
        
        # Save results
        csv_path = f"{output_dir}/{asset_name.lower().replace('-', '_')}_benchmark_results.csv"
        results_df.to_csv(csv_path, index=False)
        print(f"   → Saved to {csv_path}")
    
    # Create summary table
    print("\n" + "="*70)
    print("📊 SUMMARY TABLE")
    print("="*70)
    
    for asset_name, df in all_results.items():
        print(f"\n{asset_name}:")
        print(df.to_string(index=False))
    
    print("\n✅ BENCHMARK COMPARISON COMPLETE")

if __name__ == "__main__":
    main()
