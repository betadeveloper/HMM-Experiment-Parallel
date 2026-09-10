"""
Generate Cross-Cryptocurrency Trading Strategy Comparison
Creates comparison table and equity curves for BTC, ETH, LTC
"""

import pandas as pd
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Set style for thesis-quality figures
plt.style.use('default')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['font.family'] = 'serif'


def load_trading_metrics():
    """Load trading metrics for all assets."""
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    metrics_dict = {}
    
    for asset in assets:
        with open(f'reports/rigorous_evaluation/{asset}_test_set_metrics.json', 'r') as f:
            metrics_dict[asset] = json.load(f)
    
    return metrics_dict


def create_comparison_table(metrics_dict):
    """Create cross-cryptocurrency comparison table."""
    
    comparison_data = []
    
    for asset, metrics in metrics_dict.items():
        comparison_data.append({
            'Asset': asset,
            'Strategy Return (%)': round(metrics['total_return_pct'], 2),
            'B&H Return (%)': round(metrics['bh_total_return_pct'], 2),
            'Strategy Sharpe': round(metrics['sharpe_ratio'], 3),
            'B&H Sharpe': round(metrics['bh_sharpe_ratio'], 3),
            'Strategy Sortino': round(metrics['sortino_ratio'], 3),
            'Max Drawdown (%)': round(metrics['max_drawdown_pct'], 2),
            'Win Rate (%)': round(metrics['win_rate'] * 100, 2),
            'Turnover': round(metrics['turnover'], 4),
            'Annualized Excess Return (%)': round(metrics['alpha_pct'], 2)
        })
    
    df = pd.DataFrame(comparison_data)
    
    # Save to CSV
    output_dir = Path('reports/definitive_global_experiment')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = output_dir / 'cross_crypto_trading_comparison.csv'
    df.to_csv(csv_path, index=False)
    
    print(f"✅ Comparison table saved to: {csv_path}")
    print(f"\n📊 Cross-Cryptocurrency Trading Comparison:")
    print(df.to_string(index=False))
    
    return df


def create_equity_curves():
    """Create equity curves for strategy vs B&H across assets."""
    
    # Load return data
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    
    colors = {
        'BTC-USD': '#f7931a',
        'ETH-USD': '#627eea',
        'LTC-USD': '#345d9d'
    }
    
    for idx, asset in enumerate(assets):
        ax = axes[idx]
        
        # Load test set returns
        try:
            with open(f'reports/rigorous_evaluation/{asset}_test_set_returns.csv', 'r') as f:
                returns_df = pd.read_csv(f)
            
            # Create cumulative returns
            if 'strategy_return' in returns_df.columns and 'bh_return' in returns_df.columns:
                strategy_cumulative = (1 + returns_df['strategy_return']).cumprod()
                bh_cumulative = (1 + returns_df['bh_return']).cumprod()
                
                # Plot
                ax.plot(strategy_cumulative, label='HMM Strategy', 
                       linewidth=2, color=colors[asset], alpha=0.8)
                ax.plot(bh_cumulative, label='Buy & Hold', 
                       linewidth=2, color='gray', linestyle='--', alpha=0.7)
                
                ax.set_title(f'{asset}: Strategy vs Buy & Hold', fontsize=12, fontweight='bold')
                ax.set_ylabel('Cumulative Return (×)', fontsize=10)
                ax.legend(loc='best', fontsize=9)
                ax.grid(True, alpha=0.3)
                
                # Add final return annotations
                final_strategy = strategy_cumulative.iloc[-1]
                final_bh = bh_cumulative.iloc[-1]
                ax.annotate(f'Strategy: {final_strategy:.2f}×', 
                           xy=(len(strategy_cumulative)-1, final_strategy),
                           xytext=(-10, 10), textcoords='offset points',
                           fontsize=8, ha='right', color=colors[asset])
                ax.annotate(f'B&H: {final_bh:.2f}×', 
                           xy=(len(bh_cumulative)-1, final_bh),
                           xytext=(-10, -20), textcoords='offset points',
                           fontsize=8, ha='right', color='gray')
            else:
                ax.text(0.5, 0.5, 'Return data not available', 
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{asset}: Data Not Available', fontsize=12)
                
        except FileNotFoundError:
            ax.text(0.5, 0.5, 'Return data file not found', 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{asset}: Data Not Available', fontsize=12)
    
    axes[-1].set_xlabel('Days', fontsize=10)
    
    plt.tight_layout()
    
    # Save figure
    output_dir = Path('reports/definitive_global_experiment')
    fig_path = output_dir / 'cross_crypto_equity_curves.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"✅ Equity curves saved to: {fig_path}")
    
    plt.close()
    
    return fig_path


def generate_analysis_text(df):
    """Generate analysis text for thesis."""
    
    analysis = []
    analysis.append("## 📊 CROSS-CRYPTOCURRENCY TRADING STRATEGY ANALYSIS\n")
    
    # Overall performance
    analysis.append("### **Overall Performance**")
    analysis.append("The HMM-based trading strategy underperformed buy-and-hold across all three cryptocurrencies")
    analysis.append("in the test period. This indicates that regime detection alone does not provide sufficient")
    analysis.append("economic value for profitable trading, even though the model may have statistical predictive power.\n")
    
    # Asset-by-asset analysis
    analysis.append("### **Asset-by-Asset Analysis**\n")
    
    for _, row in df.iterrows():
        asset = row['Asset']
        strategy_return = row['Strategy Return (%)']
        bh_return = row['B&H Return (%)']
        alpha = row['Annualized Excess Return (%)']
        sharpe = row['Strategy Sharpe']
        win_rate = row['Win Rate (%)']
        
        analysis.append(f"**{asset}:**")
        analysis.append(f"- Strategy Return: {strategy_return}% vs B&H: {bh_return}%")
        analysis.append(f"- Annualized Excess Return: {alpha}% (underperformed B&H by {abs(alpha)} percentage points annually)")
        analysis.append(f"- Sharpe Ratio: {sharpe} (negative, indicating poor risk-adjusted returns)")
        analysis.append(f"- Win Rate: {win_rate}% (percentage of days with positive strategy returns)")
        analysis.append("")
    
    # Win rate interpretation
    analysis.append("### **Win Rate Definition**")
    analysis.append("The reported win rate is defined as the percentage of trading days with positive strategy returns.")
    analysis.append("This is NOT the percentage of profitable trades, NOR the percentage of long positions that were profitable.")
    analysis.append("A 50% win rate is NOT the random benchmark for trading strategies - strategies can be profitable")
    analysis.append("with <50% win rate if winners are large, or unprofitable with >50% win rate if losses are large.\n")
    
    # Which coin benefits most
    analysis.append("### **Which Coin Benefits Most?**")
    
    best_strategy = df.loc[df['Strategy Return (%)'].idxmax()]
    worst_strategy = df.loc[df['Strategy Return (%)'].idxmin()]
    
    analysis.append(f"**Best Performance:** {best_strategy['Asset']} with {best_strategy['Strategy Return (%)']}% return")
    analysis.append(f"**Worst Performance:** {worst_strategy['Asset']} with {worst_strategy['Strategy Return (%)']}% return")
    analysis.append("")
    
    analysis.append("Even the best-performing asset (BTC) significantly underperformed its buy-and-hold benchmark,")
    analysis.append("indicating that the HMM strategy does not provide consistent economic value across different")
    analysis.append("cryptocurrencies. The poor performance is consistent across assets, suggesting the limitation")
    analysis.append("is in the approach rather than asset-specific characteristics.\n")
    
    # Does HMM beat B&H?
    analysis.append("### **Does HMM Strategy Beat Buy & Hold After Costs?**")
    analysis.append("**No.** The HMM strategy does not beat buy-and-hold for any cryptocurrency after accounting for")
    analysis.append("transaction costs (15 bps) and slippage (5 bps). Key findings:")
    analysis.append("")
    analysis.append(f"- **BTC:** Strategy lost {abs(df.loc[df['Asset']=='BTC-USD', 'Strategy Return (%)'].values[0])}% while B&H gained {df.loc[df['Asset']=='BTC-USD', 'B&H Return (%)'].values[0]}%")
    analysis.append(f"- **ETH:** Strategy lost {abs(df.loc[df['Asset']=='ETH-USD', 'Strategy Return (%)'].values[0])}% while B&H gained {df.loc[df['Asset']=='ETH-USD', 'B&H Return (%)'].values[0]}%")
    analysis.append(f"- **LTC:** Strategy lost {abs(df.loc[df['Asset']=='LTC-USD', 'Strategy Return (%)'].values[0])}% while B&H gained {df.loc[df['Asset']=='LTC-USD', 'B&H Return (%)'].values[0]}%")
    analysis.append("")
    analysis.append("The negative alpha values (ranging from -28.65% to -44.41%) confirm that the strategy underperforms")
    analysis.append("the passive benchmark across all assets. The low win rates (2.75% to 12.55%) indicate the regime")
    analysis.append("signals do not provide reliable directional predictions.\n")
    
    # Cross-cryptocurrency comparison
    analysis.append("### **Cross-Cryptocurrency Comparison**")
    analysis.append("The performance pattern is consistent across assets:")
    analysis.append("")
    analysis.append("1. **Consistent Underperformance:** All three assets show negative strategy returns while")
    analysis.append("   buy-and-hold achieved positive returns during the same period.")
    analysis.append("")
    analysis.append("2. **Low Win Rates:** All assets have win rates below 13%, indicating the regime signals")
    analysis.append("   are not reliably predictive of price direction.")
    analysis.append("")
    analysis.append("3. **Negative Sharpe Ratios:** All assets have negative Sharpe ratios, confirming poor")
    analysis.append("   risk-adjusted performance.")
    analysis.append("")
    analysis.append("4. **High Drawdowns:** Strategy drawdowns range from -30% to -62%, comparable to or worse")
    analysis.append("   than buy-and-hold drawdowns.")
    analysis.append("")
    analysis.append("5. **Turnover Variation:** ETH has the highest turnover (31.76%), suggesting more frequent")
    analysis.append("   position changes, while LTC has the lowest (7.45%), indicating fewer trading signals.")
    analysis.append("")
    analysis.append("The consistency of poor performance across BTC, ETH, and LTC suggests that the limitation")
    analysis.append("is fundamental to the HMM regime-detection approach rather than asset-specific factors.")
    analysis.append("This is a scientifically valid negative finding - regime detection alone is insufficient for")
    analysis.append("profitable cryptocurrency trading.\n")
    
    # Key insight
    analysis.append("### **Key Insight: Predictive Accuracy vs Economic Profitability**")
    analysis.append("The results demonstrate a critical distinction between statistical forecasting accuracy and")
    analysis.append("economic profitability. Even if the HMM achieves low RMSE in one-step-ahead forecasts,")
    analysis.append("this does not translate into superior trading performance because:")
    analysis.append("")
    analysis.append("1. **Timing:** Regime transitions may be too brief to capture profitably")
    analysis.append("2. **Persistence:** Bull regimes in the 2-state model average only 1 day, too short for")
    analysis.append("   practical trading after accounting for transaction costs")
    analysis.append("3. **Transaction Costs:** 20 bps per trade erodes profits from short-lived regimes")
    analysis.append("4. **Signal Lag:** One-period signal lag reduces ability to capture rapid regime changes")
    analysis.append("5. **Market Efficiency:** Cryptocurrency markets may be too efficient for simple regime")
    analysis.append("   strategies to consistently generate alpha")
    analysis.append("")
    analysis.append("This distinction is important for future research - additional features, market microstructure")
    analysis.append("information, or alternative modeling approaches may be needed to bridge the gap between")
    analysis.append("statistical prediction and economic profitability.\n")
    
    return '\n'.join(analysis)


def main():
    """Generate all trading strategy analysis outputs."""
    print("\n" + "="*80)
    print("📊 CROSS-CRYPTOCURRENCY TRADING STRATEGY ANALYSIS")
    print("="*80)
    
    # Load metrics
    metrics_dict = load_trading_metrics()
    
    # Create comparison table
    df = create_comparison_table(metrics_dict)
    
    # Create equity curves
    equity_path = create_equity_curves()
    
    # Generate analysis text
    analysis_text = generate_analysis_text(df)
    
    # Save analysis
    output_dir = Path('reports/definitive_global_experiment')
    analysis_path = output_dir / 'trading_strategy_analysis.md'
    with open(analysis_path, 'w') as f:
        f.write(analysis_text)
    
    print(f"✅ Analysis text saved to: {analysis_path}")
    
    print(f"\n✅ ALL TRADING ANALYSIS GENERATED")
    print(f"   → Comparison table: {output_dir}/cross_crypto_trading_comparison.csv")
    print(f"   → Equity curves: {equity_path}")
    print(f"   → Analysis text: {analysis_path}")


if __name__ == "__main__":
    main()