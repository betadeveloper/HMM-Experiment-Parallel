import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def calculate_drawdown(cumulative_returns):
    """Calculate the drawdown series and max drawdown."""
    peak = cumulative_returns.cummax()
    drawdown = (cumulative_returns - peak) / peak
    return drawdown, drawdown.min()

def backtest_strategy(df, state_col='state_label', return_col='log_return', buy_regimes=None, fee=0.001, slippage=0.0005):
    """
    Backtest a regime-based strategy with transaction costs.
    
    Args:
        df: DataFrame with at least return_col and state_col.
        state_col: Column name for regimes.
        return_col: Column name for log returns.
        buy_regimes: List of regimes to be 'Long' (1). Others will be 'Neutral' (0).
        fee: Transaction fee (e.g., 0.001 for 0.1%).
        slippage: Slippage cost (e.g., 0.0005 for 0.05%).
        
    Returns:
        DataFrame with strategy returns and cumulative returns.
    """
    if buy_regimes is None:
        buy_regimes = ['High-return (bull-like)']
        
    df = df.copy()
    
    # Strategy: Position at t is based on state at t-1 (avoiding look-ahead bias)
    df['position'] = 0
    df.loc[df[state_col].shift(1).isin(buy_regimes), 'position'] = 1
    
    # Detect trades (position changes)
    df['trades'] = df['position'].diff().abs().fillna(0)
    
    # Calculate costs
    total_cost_pct = fee + slippage
    df['costs'] = df['trades'] * total_cost_pct
    
    # Strategy log returns
    # We apply costs at the time of trade. Since we use log returns for return_col,
    # we should ideally subtract costs from simple returns, but for small costs,
    # we can approximate in log space: log(1+r - cost) approx log(1+r) - cost
    df['strategy_return'] = df['position'] * df[return_col] - df['costs']
    
    # Cumulative returns (arithmetic for visualization)
    df['cum_bh_return'] = np.exp(df[return_col].cumsum())
    df['cum_strategy_return'] = np.exp(df['strategy_return'].cumsum())
    
    return df

def calculate_performance_metrics(returns_series, position_series=None, risk_free_rate=0.0):
    """Calculate key performance metrics."""
    # Convert log returns to simple returns for metrics if necessary
    cum_returns = np.exp(returns_series.cumsum())
    total_return = cum_returns.iloc[-1] - 1
    
    # Annualized return (assuming daily data)
    n_days = len(returns_series)
    annualized_return = (1 + total_return)**(365.25 / n_days) - 1
    
    # Annualized volatility
    annualized_vol = returns_series.std() * np.sqrt(365.25)
    
    # Sharpe Ratio
    sharpe_ratio = (annualized_return - risk_free_rate) / annualized_vol if annualized_vol != 0 else 0
    
    # Sortino Ratio
    negative_returns = returns_series[returns_series < 0]
    downside_std = negative_returns.std() * np.sqrt(365.25)
    sortino_ratio = (annualized_return - risk_free_rate) / downside_std if downside_std != 0 else 0
    
    # Win Rate (percentage of positive return days)
    win_rate = (returns_series > 0).sum() / len(returns_series) if len(returns_series) > 0 else 0
    
    # Max Drawdown
    _, max_dd = calculate_drawdown(cum_returns)
    
    # Turnover (if position series is provided)
    turnover = 0
    if position_series is not None:
        turnover = position_series.diff().abs().sum() / n_days
    
    return {
        "Total Return": total_return,
        "Ann. Return": annualized_return,
        "Ann. Volatility": annualized_vol,
        "Sharpe Ratio": sharpe_ratio,
        "Sortino Ratio": sortino_ratio,
        "Win Rate": win_rate,
        "Max Drawdown": max_dd,
        "Turnover": turnover
    }

def plot_backtest_results(df, asset_name="", save_path=None):
    """Plot cumulative returns and drawdowns."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    
    ax1.plot(df.index, df['cum_bh_return'], label='Buy & Hold', color='#555555', linestyle='--', alpha=0.8)
    ax1.plot(df.index, df['cum_strategy_return'], label='HMM Strategy', color='#1f77b4', linewidth=2)
    ax1.set_title(f"Cumulative Returns: {asset_name}", fontsize=16)
    ax1.set_ylabel("Cumulative Multiplier", fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # Drawdown
    bh_dd, _ = calculate_drawdown(df['cum_bh_return'])
    strat_dd, _ = calculate_drawdown(df['cum_strategy_return'])
    
    ax2.fill_between(df.index, 0, bh_dd, color='#555555', alpha=0.15, label='B&H Drawdown')
    ax2.fill_between(df.index, 0, strat_dd, color='#d62728', alpha=0.25, label='Strategy Drawdown')
    ax2.set_ylabel("Drawdown", fontsize=12)
    ax2.set_xlabel("Date", fontsize=12)
    ax2.legend(loc='lower left')
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_strategy_logic(df, asset_name="", save_path=None):
    """
    Visualize how the trading strategy works: price, regimes, and signals.
    """
    # Use only a recent window for better visibility if data is too long
    if len(df) > 365:
        plot_df = df.tail(365).copy()
        title_suffix = " (Last 1 Year)"
    else:
        plot_df = df.copy()
        title_suffix = ""

    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Regime colors (same as hmm_model.py)
    regime_colors = {
        "Low-return (bear-like)": '#d62728',  # Red
        "High-return (bull-like)": '#1f77b4', # Blue
        "Neutral": '#7f7f7f'                 # Grey
    }
    
    # Plot price
    ax.plot(plot_df.index, plot_df['close'], color='black', linewidth=1.5, label='Close Price', alpha=0.8)
    
    # Shaded background for regimes
    # We find contiguous blocks of the same regime to reduce number of collections
    plot_df['regime_change'] = plot_df['state_label'] != plot_df['state_label'].shift(1)
    change_indices = plot_df.index[plot_df['regime_change']].tolist() + [plot_df.index[-1]]
    
    for i in range(len(change_indices) - 1):
        start = change_indices[i]
        end = change_indices[i+1]
        regime_val = plot_df.loc[start, 'state_label']
        if isinstance(regime_val, pd.Series):
            regime_val = regime_val.iloc[0]
        ax.axvspan(start, end, color=regime_colors.get(regime_val, 'grey'), alpha=0.15)

    # Buy/Sell signals
    # Buy when position changes from 0 to 1
    # Sell when position changes from 1 to 0
    plot_df['signal_change'] = plot_df['position'].diff()
    buys = plot_df[plot_df['signal_change'] == 1]
    sells = plot_df[plot_df['signal_change'] == -1]
    
    ax.scatter(buys.index, buys['close'], marker='^', color='green', s=100, label='Buy Signal (Enter Long)', zorder=5)
    ax.scatter(sells.index, sells['close'], marker='v', color='red', s=100, label='Sell Signal (Exit to Neutral)', zorder=5)
    
    # Add a custom legend for regimes
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color='black', lw=1.5, label='Price'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='green', markersize=10, label='Buy (Long)'),
        Line2D([0], [0], marker='v', color='w', markerfacecolor='red', markersize=10, label='Sell (Neutral)'),
        Line2D([0], [0], color='w', marker='s', markersize=10, markerfacecolor='#1f77b4', alpha=0.3, label='Bull Regime'),
        Line2D([0], [0], color='w', marker='s', markersize=10, markerfacecolor='#d62728', alpha=0.3, label='Bear Regime'),
        Line2D([0], [0], color='w', marker='s', markersize=10, markerfacecolor='#7f7f7f', alpha=0.3, label='Neutral Regime'),
    ]
    ax.legend(handles=legend_elements, loc='best')
    
    ax.set_title(f"Strategy Logic & Regime Identification: {asset_name}{title_suffix}", fontsize=16)
    ax.set_ylabel("Price (USD)", fontsize=12)
    ax.set_xlabel("Date", fontsize=12)
    ax.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_thesis_performance_table(summary_df, save_path=None):
    """
    Generate a formatted table for a master's thesis.
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('off')
    
    # Prepare data for plotting
    df_plot = summary_df.copy()
    
    # Rename columns for better readability in thesis
    rename_map = {
        'asset': 'Asset',
        'bh_total_return_oos': 'B&H Ret',
        'strat_total_return_oos': 'HMM Ret',
        'bh_sharpe_oos': 'B&H Sharpe',
        'strat_sharpe_oos': 'HMM Sharpe',
        'bh_sortino_oos': 'B&H Sortino',
        'strat_sortino_oos': 'HMM Sortino',
        'bh_max_dd_oos': 'B&H MaxDD',
        'strat_max_dd_oos': 'HMM MaxDD',
        'strat_win_rate_oos': 'HMM Win%',
        'strat_turnover_oos': 'Turnover'
    }
    df_plot = df_plot.rename(columns=rename_map)
    
    # Reorder columns
    cols = ['Asset', 'B&H Ret', 'HMM Ret', 'B&H Sharpe', 'HMM Sharpe', 'B&H MaxDD', 'HMM MaxDD', 'HMM Win%', 'Turnover']
    # Filter only available columns
    cols = [c for c in cols if c in df_plot.columns]
    df_plot = df_plot[cols]
    
    # Format values
    for col in df_plot.columns:
        if 'Ret' in col or 'MaxDD' in col or 'Win%' in col:
            df_plot[col] = df_plot[col].apply(lambda x: f"{x*100:.2f}%")
        elif 'Sharpe' in col or 'Sortino' in col or 'Turnover' in col:
            df_plot[col] = df_plot[col].apply(lambda x: f"{x:.2f}")

    # Create table
    table = ax.table(
        cellText=df_plot.values,
        colLabels=df_plot.columns,
        cellLoc='center',
        loc='center'
    )
    
    # Styling
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 2.0)
    
    # Header styling
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight='bold', color='white')
            cell.set_facecolor('#1f77b4') # Scientific Blue
        elif row > 0 and col == 0:
            cell.set_text_props(weight='bold')
    
    plt.title("Trading Strategy Performance: HMM vs Buy & Hold (Out-of-Sample)", fontsize=16, pad=20)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def generate_latex_table(summary_df, save_path):
    """Generate a LaTeX table for the thesis."""
    df_latex = summary_df.copy()
    rename_map = {
        'asset': 'Asset',
        'bh_total_return_oos': r'B\&H Return',
        'strat_total_return_oos': r'HMM Return',
        'bh_sharpe_oos': r'B\&H Sharpe',
        'strat_sharpe_oos': r'HMM Sharpe',
        'bh_sortino_oos': r'B\&H Sortino',
        'strat_sortino_oos': r'HMM Sortino',
        'bh_max_dd_oos': r'B\&H MaxDD',
        'strat_max_dd_oos': r'HMM MaxDD',
        'strat_win_rate_oos': r'HMM Win\%',
        'strat_turnover_oos': r'Turnover'
    }
    df_latex = df_latex.rename(columns=rename_map)
    cols = ['Asset', r'B\&H Return', r'HMM Return', r'B\&H Sharpe', r'HMM Sharpe', r'B\&H MaxDD', r'HMM MaxDD', r'HMM Win\%', r'Turnover']
    # Filter only available columns
    cols = [c for c in cols if c in df_latex.columns]
    df_latex = df_latex[cols]
    
    for col in df_latex.columns:
        if 'Return' in col or 'MaxDD' in col or 'Win\%' in col:
            df_latex[col] = df_latex[col].apply(lambda x: f"{x*100:.2f}" + r"\%")
        elif 'Sharpe' in col or 'Sortino' in col or 'Turnover' in col:
            df_latex[col] = df_latex[col].apply(lambda x: f"{x:.2f}")

    latex_str = df_latex.to_latex(index=False, caption="Trading Strategy Performance Comparison (Out-of-Sample)", label="tab:strategy_performance")
    
    with open(save_path, 'w') as f:
        f.write(latex_str)

def save_formatted_excel(summary_df, save_path):
    """Save performance summary to Excel."""
    with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
        summary_df.to_excel(writer, index=False, sheet_name='Strategy Performance')
