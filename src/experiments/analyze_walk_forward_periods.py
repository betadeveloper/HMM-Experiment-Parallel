#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_walk_forward_periods():
    """
    Analyze walk-forward results to identify specific periods where strategy 
    performed well vs poorly, rather than whole-sample analysis.
    """
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    results_dir = Path("reports/rigorous_evaluation")
    
    all_results = []
    
    for asset in assets:
        csv_path = results_dir / f"{asset}_walk_forward_individual.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            df['asset'] = asset
            all_results.append(df)
    
    if not all_results:
        print("No walk-forward results found")
        return
    
    combined_df = pd.concat(all_results, ignore_index=True)
    
    # Convert date columns
    for col in ['train_start', 'train_end', 'test_start', 'test_end']:
        combined_df[col] = pd.to_datetime(combined_df[col])
    
    # Categorize periods by performance
    combined_df['performance_category'] = pd.cut(
        combined_df['alpha_pct'],
        bins=[-np.inf, -20, -5, 5, 20, np.inf],
        labels=['Strong Underperformance', 'Underperformance', 'Neutral', 'Outperformance', 'Strong Outperformance']
    )
    
    # Categorize by market conditions (based on B&H return)
    combined_df['market_condition'] = pd.cut(
        combined_df['bh_total_return_pct'],
        bins=[-np.inf, -10, 0, 20, 50, np.inf],
        labels=['Strong Bear', 'Bear', 'Neutral', 'Bull', 'Strong Bull']
    )
    
    # Summary statistics
    print("="*70)
    print("WALK-FORWARD PERIOD ANALYSIS")
    print("="*70)
    
    print("\n📊 PERFORMANCE BY ASSET:")
    for asset in assets:
        asset_df = combined_df[combined_df['asset'] == asset]
        positive_periods = (asset_df['alpha_pct'] > 0).sum()
        total_periods = len(asset_df)
        mean_alpha = asset_df['alpha_pct'].mean()
        mean_bh = asset_df['bh_total_return_pct'].mean()
        
        print(f"\n{asset}:")
        print(f"  Total periods: {total_periods}")
        print(f"  Positive alpha periods: {positive_periods} ({positive_periods/total_periods*100:.1f}%)")
        print(f"  Mean alpha: {mean_alpha:.2f}%")
        print(f"  Mean B&H return: {mean_bh:.2f}%")
        print(f"  Best period: {asset_df['alpha_pct'].max():.2f}% (iteration {asset_df.loc[asset_df['alpha_pct'].idxmax(), 'iteration']})")
        print(f"  Worst period: {asset_df['alpha_pct'].min():.2f}% (iteration {asset_df.loc[asset_df['alpha_pct'].idxmin(), 'iteration']})")
    
    print("\n📈 PERFORMANCE BY MARKET CONDITION:")
    condition_summary = combined_df.groupby('market_condition').agg({
        'alpha_pct': ['mean', 'std', 'count'],
        'total_return_pct': 'mean',
        'bh_total_return_pct': 'mean'
    }).round(2)
    print(condition_summary)
    
    print("\n🎯 BEST PERFORMING PERIODS (Alpha > 5%):")
    best_periods = combined_df[combined_df['alpha_pct'] > 5].sort_values('alpha_pct', ascending=False)
    if len(best_periods) > 0:
        for _, row in best_periods.head(10).iterrows():
            print(f"  {row['asset']}: {row['alpha_pct']:.2f}% alpha (B&H: {row['bh_total_return_pct']:.2f}%)")
            print(f"    Period: {row['test_start'].date()} to {row['test_end'].date()}")
            print(f"    Market: {row['market_condition']}")
    else:
        print("  No periods with alpha > 5%")
    
    print("\n⚠️ WORST PERFORMING PERIODS (Alpha < -20%):")
    worst_periods = combined_df[combined_df['alpha_pct'] < -20].sort_values('alpha_pct')
    if len(worst_periods) > 0:
        for _, row in worst_periods.head(10).iterrows():
            print(f"  {row['asset']}: {row['alpha_pct']:.2f}% alpha (B&H: {row['bh_total_return_pct']:.2f}%)")
            print(f"    Period: {row['test_start'].date()} to {row['test_end'].date()}")
            print(f"    Market: {row['market_condition']}")
    else:
        print("  No periods with alpha < -20%")
    
    # Create visualizations
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Alpha distribution by asset
    ax1 = axes[0, 0]
    for asset in assets:
        asset_df = combined_df[combined_df['asset'] == asset]
        ax1.hist(asset_df['alpha_pct'], bins=10, alpha=0.6, label=asset)
    ax1.axvline(0, color='black', linestyle='--', linewidth=1)
    ax1.set_xlabel('Alpha (%)', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Alpha Distribution by Asset', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Strategy vs B&H returns by period
    ax2 = axes[0, 1]
    colors = {'BTC-USD': '#f7931a', 'ETH-USD': '#627eea', 'LTC-USD': '#345d9d'}
    for asset in assets:
        asset_df = combined_df[combined_df['asset'] == asset]
        ax2.scatter(asset_df['bh_total_return_pct'], asset_df['total_return_pct'], 
                   alpha=0.6, color=colors.get(asset, 'gray'), label=asset, s=50)
    ax2.plot([-100, 400], [-100, 400], 'k--', linewidth=1, label='Equal Performance')
    ax2.set_xlabel('B&H Return (%)', fontsize=12)
    ax2.set_ylabel('Strategy Return (%)', fontsize=12)
    ax2.set_title('Strategy vs B&H Returns by Period', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Alpha by market condition
    ax3 = axes[1, 0]
    condition_data = combined_df.groupby(['market_condition', 'asset'])['alpha_pct'].mean().unstack()
    condition_data.plot(kind='bar', ax=ax3, alpha=0.8)
    ax3.set_xlabel('Market Condition', fontsize=12)
    ax3.set_ylabel('Mean Alpha (%)', fontsize=12)
    ax3.set_title('Alpha by Market Condition', fontsize=14, fontweight='bold')
    ax3.legend(title='Asset')
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.axhline(0, color='black', linestyle='--', linewidth=1)
    
    # 4. Win rate by asset
    ax4 = axes[1, 1]
    win_rates = combined_df.groupby('asset').apply(lambda x: (x['alpha_pct'] > 0).mean() * 100)
    win_rates.plot(kind='bar', ax=ax4, color=[colors.get(asset, 'gray') for asset in win_rates.index], alpha=0.8)
    ax4.set_xlabel('Asset', fontsize=12)
    ax4.set_ylabel('Win Rate (%)', fontsize=12)
    ax4.set_title('Win Rate (Periods with Positive Alpha)', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    ax4.axhline(50, color='red', linestyle='--', linewidth=1, label='50% threshold')
    ax4.legend()
    
    plt.tight_layout()
    
    output_dir = Path("reports/rigorous_evaluation/plots")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "walk_forward_period_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved period analysis plot to {output_path}")
    
    # Save detailed results
    summary_path = output_dir / "walk_forward_period_summary.csv"
    combined_df.to_csv(summary_path, index=False)
    print(f"✓ Saved period summary to {summary_path}")
    
    print("\n✅ WALK-FORWARD PERIOD ANALYSIS COMPLETE")

if __name__ == "__main__":
    analyze_walk_forward_periods()
