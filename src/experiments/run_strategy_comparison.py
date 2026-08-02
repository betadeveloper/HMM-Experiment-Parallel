#!/usr/bin/env python3
"""
Comprehensive Strategy Comparison Table
Compares HMM 4-state strategy against all benchmarks
"""

import pandas as pd
import json
from pathlib import Path

def load_hmm_results():
    """Load HMM 4-state strategy results."""
    hmm_results = {}
    
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    
    for asset in assets:
        asset_key = asset.lower().replace('-', '_')
        params_file = f'data/processed/{asset_key}_best_params.json'
        
        if Path(params_file).exists():
            with open(params_file, 'r') as f:
                params = json.load(f)
            hmm_results[asset] = {
                'n_states': params['n_states'],
                'covariance_type': params['covariance_type'],
                'bic': params['bic']
            }
    
    # Load performance metrics from optimized strategy results
    perf_file = 'reports/optimized_strategy/all_assets_performance_metrics.csv'
    if Path(perf_file).exists():
        df = pd.read_csv(perf_file)
        for _, row in df.iterrows():
            asset = row['asset']
            if asset in hmm_results:
                hmm_results[asset].update({
                    'total_return': row['Strategy Return (%)'],
                    'bh_return': row['BH Return (%)'],
                    'alpha': row['Outperformance (%)'],
                    'strategy_sharpe': row['Strategy Sharpe'],
                    'bh_sharpe': row['BH Sharpe'],
                    'max_drawdown': row['Strategy Max DD (%)']
                })
    
    return hmm_results

def load_benchmark_results():
    """Load benchmark strategy results."""
    benchmark_results = {}
    
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    
    for asset in assets:
        asset_key = asset.lower().replace('-', '_')
        benchmark_file = f'reports/benchmark_comparison/{asset_key}_benchmark_results.csv'
        
        if Path(benchmark_file).exists():
            df = pd.read_csv(benchmark_file)
            benchmark_results[asset] = df
    
    return benchmark_results

def create_comparison_table():
    """Create comprehensive comparison table."""
    hmm_results = load_hmm_results()
    benchmark_results = load_benchmark_results()
    
    all_data = []
    
    for asset in ['BTC-USD', 'ETH-USD', 'LTC-USD']:
        if asset not in hmm_results:
            continue
        
        # Add HMM results
        hmm = hmm_results[asset]
        all_data.append({
            'Asset': asset,
            'Strategy': 'HMM (4-state)',
            'n_states': hmm['n_states'],
            'cov_type': hmm['covariance_type'],
            'Total Return (%)': hmm['total_return'],
            'B&H Return (%)': hmm['bh_return'],
            'Alpha (%)': hmm['alpha'],
            'Sharpe': hmm['strategy_sharpe'],
            'Max DD (%)': hmm['max_drawdown']
        })
        
        # Add benchmark results
        if asset in benchmark_results:
            benchmarks = benchmark_results[asset]
            for _, row in benchmarks.iterrows():
                all_data.append({
                    'Asset': asset,
                    'Strategy': row['strategy'],
                    'n_states': '-',
                    'cov_type': '-',
                    'Total Return (%)': row['total_return'],
                    'B&H Return (%)': row['bh_return'],
                    'Alpha (%)': row['alpha'],
                    'Sharpe': row['strategy_sharpe'],
                    'Max DD (%)': row['max_drawdown']
                })
    
    df = pd.DataFrame(all_data)
    
    # Reorder columns
    df = df[['Asset', 'Strategy', 'n_states', 'cov_type', 'Total Return (%)', 'B&H Return (%)', 'Alpha (%)', 'Sharpe', 'Max DD (%)']]
    
    return df

def main():
    """Create and save comparison table."""
    print("\n" + "="*70)
    print("📊 COMPREHENSIVE STRATEGY COMPARISON")
    print("="*70)
    
    df = create_comparison_table()
    
    # Print table
    print("\n" + df.to_string(index=False))
    
    # Save to CSV
    output_dir = "reports/strategy_comparison"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    csv_path = f"{output_dir}/all_strategies_comparison.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n   → Saved to {csv_path}")
    
    # Create summary by asset
    print("\n" + "="*70)
    print("📊 SUMMARY BY ASSET")
    print("="*70)
    
    for asset in ['BTC-USD', 'ETH-USD', 'LTC-USD']:
        asset_df = df[df['Asset'] == asset]
        print(f"\n{asset}:")
        print(asset_df[['Strategy', 'Total Return (%)', 'Alpha (%)', 'Sharpe', 'Max DD (%)']].to_string(index=False))
    
    # Identify best performing strategy for each asset
    print("\n" + "="*70)
    print("🏆 BEST PERFORMING STRATEGY (by Sharpe Ratio)")
    print("="*70)
    
    for asset in ['BTC-USD', 'ETH-USD', 'LTC-USD']:
        asset_df = df[df['Asset'] == asset].copy()
        best_row = asset_df.loc[asset_df['Sharpe'].idxmax()]
        print(f"\n{asset}: {best_row['Strategy']} (Sharpe: {best_row['Sharpe']:.3f})")
    
    print("\n✅ COMPARISON COMPLETE")

if __name__ == "__main__":
    main()
