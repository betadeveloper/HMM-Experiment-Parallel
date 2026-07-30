import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys
import os

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.backtest import (
    backtest_strategy, 
    calculate_performance_metrics, 
    plot_backtest_results,
    plot_strategy_logic,
    plot_thesis_performance_table,
    save_formatted_excel,
    generate_latex_table
)

def run_backtest_for_asset(file_path, asset_name, output_dir):
    print(f"\n📈 Running backtest for {asset_name}...")
    
    if not Path(file_path).exists():
        print(f"   ⚠️ File not found: {file_path}")
        return None
        
    df = pd.read_csv(file_path)
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'])
        df.set_index('time', inplace=True)
    
    # Define strategy regimes
    regime_returns = df.groupby('state_label')['log_return'].mean()
    print("   Mean log returns per regime:")
    print(regime_returns)
    
    # We'll use all regimes with positive mean returns
    buy_regimes = regime_returns[regime_returns > 0].index.tolist()
    print(f"   Buy regimes: {buy_regimes}")
    
    # Run backtest
    results_df = backtest_strategy(df, buy_regimes=buy_regimes)
    
    # Split for OOS metrics (last 20%)
    train_size = int(0.8 * len(results_df))
    df_oos = results_df.iloc[train_size:]
    
    # Metrics - Full Sample
    bh_metrics = calculate_performance_metrics(df['log_return'])
    strat_metrics = calculate_performance_metrics(results_df['strategy_return'], position_series=results_df['position'])
    
    # Metrics - OOS
    bh_metrics_oos = calculate_performance_metrics(df_oos['log_return'])
    strat_metrics_oos = calculate_performance_metrics(df_oos['strategy_return'], position_series=df_oos['position'])
    
    metrics_comparison = pd.DataFrame({
        "B&H Full": bh_metrics,
        "HMM Full": strat_metrics,
        "B&H OOS": bh_metrics_oos,
        "HMM OOS": strat_metrics_oos
    }).T
    
    print("\n   Performance Comparison:")
    print(metrics_comparison)
    
    # Plots
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plot_backtest_results(
        results_df, 
        asset_name=f"{asset_name} (Full Sample)", 
        save_path=f"{output_dir}/{asset_name.lower().replace('-', '_')}_backtest_full.png"
    )
    plot_backtest_results(
        df_oos, 
        asset_name=f"{asset_name} (Out-of-Sample)", 
        save_path=f"{output_dir}/{asset_name.lower().replace('-', '_')}_backtest_oos.png"
    )
    
    # Strategy Logic Plot (Out-of-Sample)
    plot_strategy_logic(
        df_oos,
        asset_name=asset_name,
        save_path=f"{output_dir}/{asset_name.lower().replace('-', '_')}_strategy_logic.png"
    )
    
    return {
        "asset": asset_name,
        "bh_total_return_oos": bh_metrics_oos["Total Return"],
        "strat_total_return_oos": strat_metrics_oos["Total Return"],
        "bh_sharpe_oos": bh_metrics_oos["Sharpe Ratio"],
        "strat_sharpe_oos": strat_metrics_oos["Sharpe Ratio"],
        "bh_sortino_oos": bh_metrics_oos["Sortino Ratio"],
        "strat_sortino_oos": strat_metrics_oos["Sortino Ratio"],
        "bh_max_dd_oos": bh_metrics_oos["Max Drawdown"],
        "strat_max_dd_oos": strat_metrics_oos["Max Drawdown"],
        "strat_win_rate_oos": strat_metrics_oos["Win Rate"],
        "strat_turnover_oos": strat_metrics_oos["Turnover"]
    }

def main():
    output_dir = "reports/trading_strategy"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    assets = [
        {"path": "data/processed/btc_usd_features_states.csv", "name": "BTC-USD"},
        {"path": "data/processed/eth_usd_features_states.csv", "name": "ETH-USD"},
        {"path": "data/processed/ltc_usd_features_states.csv", "name": "LTC-USD"}
    ]
    
    summary_results = []
    for asset in assets:
        res = run_backtest_for_asset(asset["path"], asset["name"], output_dir)
        if res:
            summary_results.append(res)
            
    if summary_results:
        summary_df = pd.DataFrame(summary_results)
        
        # Save CSV
        summary_df.to_csv(f"{output_dir}/strategy_performance_summary.csv", index=False)
        
        # Save Formatted Excel
        save_formatted_excel(summary_df, f"{output_dir}/strategy_performance_summary.xlsx")
        
        # Save Thesis Table Plot
        plot_thesis_performance_table(summary_df, save_path=f"{output_dir}/thesis_performance_table.png")
        
        # Save LaTeX Table
        generate_latex_table(summary_df, f"{output_dir}/strategy_performance.tex")
        
        print(f"\n✅ All backtests complete. Results saved to {output_dir}/")
        print(summary_df)

if __name__ == "__main__":
    main()
