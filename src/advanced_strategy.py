"""
Advanced HMM-based Trading Strategy with Optimized Signals and Analysis
For Masters Thesis - Scientific Visualization and Performance Attribution
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats

# ==================== COLORS FOR SCIENTIFIC PLOTTING ====================
REGIME_COLORS = {
    "High-return (bull-like)": '#2ecc71',      # Professional Green
    "Low-return (bear-like)": '#e74c3c',        # Professional Red  
    "Neutral": '#95a5a6'                        # Professional Grey
}

# ==================== TRADING SIGNALS ====================

class SignalGenerator:
    """
    Generate trading signals using the single ex ante HMM strategy.
    
    This implementation follows strict methodological requirements:
    - Uses frozen state labels from training data only
    - No strategy variations or parameter tuning on test data
    - Single predefined strategy to prevent researcher degrees-of-freedom
    - Proper signal lag enforcement (t-1 information for t decisions)
    """
    
    @staticmethod
    def regime_based_signals(df, state_col='state_label', lookback=1):
        """
        Generate trading signals using the single ex ante HMM strategy.
        
        STRATEGY RULES (Ex Ante Defined):
        - Bull regime (positive expected return): LONG position (+1)
        - Neutral regime (near-zero expected return): FLAT position (0)
        - Bear regime (negative expected return): FLAT position (0)
        
        CRITICAL METHODOLOGICAL REQUIREMENTS:
        1. State labels must be frozen from training data (never re-labeled using test data)
        2. Trading signals use only information available at t-1 for decisions at t
        3. No posterior probabilities or thresholds (prevents researcher degrees-of-freedom)
        4. This is the ONLY strategy variant - no momentum filtering or other variations
        
        Mathematical Formulation:
        Signal at time t: s_t = f(S_{t-1})
        where S_{t-1} is the regime state at time t-1 (from frozen mapping)
        
        Position at time t: w_t = s_{t-1}
        Trading return: r_{p,t} = w_{t-1} * r_t - c * |w_t - w_{t-1}|
        
        Args:
            df: DataFrame with state_label column (using frozen training-based labels)
            state_col: Column name containing regime labels
            lookback: Use t-1 regime for signal (avoid look-ahead bias)
        
        Returns:
            DataFrame with 'signal' column and entry/exit markers
        """
        df = df.copy()
        
        # Signal mapping: 1 = long (bull), 0 = flat (everything else)
        # This is the ex ante defined strategy - no variations allowed
        signal_map = {
            "High-return (bull-like)": 1,      # LONG (buy signal)
            "Bull (High-return)": 1,           # LONG (alternative label format)
            "Neutral": 0,                       # FLAT (no position)
            "Low-return (bear-like)": 0,        # FLAT (avoid shorting)
            "Bear (Low-return)": 0,             # FLAT (alternative label format)
            "Strong Bear (Very Low)": 0,        # FLAT (even strong bear = flat)
        }
        
        # Use lagged regime to avoid look-ahead bias
        # This means: today's signal = yesterday's regime determination
        lagged_regime = df[state_col].shift(lookback)
        df['signal'] = lagged_regime.map(signal_map).fillna(0).astype(int)
        
        # Identify entry and exit points (regime TRANSITIONS for visualization)
        # These show WHERE the regime changed, not where we trade
        df['position_change'] = df['signal'].diff()
        df['entry'] = df['position_change'] == 1      # Transition: not-long → long
        df['exit'] = df['position_change'] == -1      # Transition: long → not-long
        
        return df


class StrategyBacktester:
    """Advanced backtesting with detailed trade analysis."""
    
    def __init__(self, df, signal_col='signal', return_col='log_return', 
                 transaction_cost=0.0015, slippage=0.0005):
        """
        Initialize backtester.
        
        Args:
            df: DataFrame with signals and returns
            signal_col: Column name for trading signal
            return_col: Column name for log returns
            transaction_cost: Transaction fee (0.15% default)
            slippage: Slippage cost (0.05% default)
        """
        self.df = df.copy()
        self.signal_col = signal_col
        self.return_col = return_col
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        
    def run(self):
        """Execute backtest and calculate all metrics."""
        df = self.df.copy()
        
        # Position: signal value represents position
        df['position'] = df[self.signal_col].fillna(0)
        
        # Detect trades
        df['prev_position'] = df['position'].shift(1).fillna(0)
        df['trades'] = (df['position'] != df['prev_position']).astype(int)
        
        # Transaction costs (only when entering/exiting)
        df['costs'] = df['trades'] * (self.transaction_cost + self.slippage)
        
        # Strategy returns
        df['strategy_return'] = df['position'] * df[self.return_col] - df['costs']
        
        # Cumulative returns
        df['cum_log_bh'] = df[self.return_col].cumsum()
        df['cum_log_strategy'] = df['strategy_return'].cumsum()
        df['cum_bh'] = np.exp(df['cum_log_bh'])
        df['cum_strategy'] = np.exp(df['cum_log_strategy'])
        
        # Drawdowns
        df['bh_drawdown'] = self._calculate_drawdown(df['cum_bh'])
        df['strategy_drawdown'] = self._calculate_drawdown(df['cum_strategy'])
        
        self.df = df
        return df
    
    @staticmethod
    def _calculate_drawdown(cum_returns):
        """Calculate running drawdown."""
        running_max = cum_returns.cummax()
        return (cum_returns - running_max) / running_max
    
    def get_trade_log(self):
        """Extract all trades with entry/exit details."""
        df = self.df.copy()
        
        # Find all position changes
        trades = []
        current_position = 0
        entry_price = None
        entry_date = None
        entry_signal = None
        
        for idx, row in df.iterrows():
            if row['trades'] == 1 and row['position'] != current_position:
                # Exit trade
                if current_position != 0:
                    trades.append({
                        'entry_date': entry_date,
                        'exit_date': idx,
                        'entry_signal': entry_signal,
                        'exit_signal': row[self.signal_col],
                        'duration': (idx - entry_date).days if hasattr(idx, 'days') else None,
                        'entry_price': entry_price,
                        'exit_price': row['close'] if 'close' in df.columns else None,
                        'position': current_position,
                        'return': (np.exp(df.loc[entry_date:idx, self.return_col].sum()) - 1) * 100
                    })
                
                # Enter new trade
                if row['position'] != 0:
                    current_position = row['position']
                    entry_date = idx
                    entry_price = row['close'] if 'close' in df.columns else None
                    entry_signal = row[self.signal_col]
                else:
                    current_position = 0
            
        return pd.DataFrame(trades)
    
    def get_metrics(self, sample_name='', include_oos=False, oos_split=0.8):
        """Calculate comprehensive performance metrics."""
        df = self.df.copy()
        
        if include_oos:
            split_idx = int(len(df) * oos_split)
            df_test = df.iloc[split_idx:]
        else:
            df_test = df
        
        bh_returns = df_test[self.return_col]
        strat_returns = df_test['strategy_return']
        
        # Total return
        bh_total = np.exp(bh_returns.sum()) - 1
        strat_total = np.exp(strat_returns.sum()) - 1
        
        # Annualized metrics
        n_days = len(df_test)
        bh_ann_return = (1 + bh_total) ** (365.25 / n_days) - 1
        strat_ann_return = (1 + strat_total) ** (365.25 / n_days) - 1
        
        bh_ann_vol = bh_returns.std() * np.sqrt(365.25)
        strat_ann_vol = strat_returns.std() * np.sqrt(365.25)
        
        # Sharpe ratio
        bh_sharpe = bh_ann_return / bh_ann_vol if bh_ann_vol > 0 else 0
        strat_sharpe = strat_ann_return / strat_ann_vol if strat_ann_vol > 0 else 0
        
        # Sortino ratio
        bh_neg = bh_returns[bh_returns < 0]
        strat_neg = strat_returns[strat_returns < 0]
        bh_downside = bh_neg.std() * np.sqrt(365.25) if len(bh_neg) > 0 else 0
        strat_downside = strat_neg.std() * np.sqrt(365.25) if len(strat_neg) > 0 else 0
        bh_sortino = bh_ann_return / bh_downside if bh_downside > 0 else 0
        strat_sortino = strat_ann_return / strat_downside if strat_downside > 0 else 0
        
        # Win rate
        bh_wins = (bh_returns > 0).sum() / len(bh_returns)
        strat_wins = (strat_returns > 0).sum() / len(strat_returns)
        
        # Max drawdown
        bh_max_dd = df_test['bh_drawdown'].min()
        strat_max_dd = df_test['strategy_drawdown'].min()
        
        # Turnover
        turnover = df_test['trades'].sum() / n_days if n_days > 0 else 0
        
        return {
            'Sample': sample_name,
            'BH Return (%)': bh_total * 100,
            'Strategy Return (%)': strat_total * 100,
            'Outperformance (%)': (strat_total - bh_total) * 100,
            'BH Ann. Return (%)': bh_ann_return * 100,
            'Strategy Ann. Return (%)': strat_ann_return * 100,
            'BH Volatility (%)': bh_ann_vol * 100,
            'Strategy Volatility (%)': strat_ann_vol * 100,
            'BH Sharpe': bh_sharpe,
            'Strategy Sharpe': strat_sharpe,
            'BH Sortino': bh_sortino,
            'Strategy Sortino': strat_sortino,
            'BH Win Rate (%)': bh_wins * 100,
            'Strategy Win Rate (%)': strat_wins * 100,
            'BH Max DD (%)': bh_max_dd * 100,
            'Strategy Max DD (%)': strat_max_dd * 100,
            'Turnover (daily)': turnover
        }


# ==================== ADVANCED VISUALIZATIONS ====================

def plot_strategy_performance_thesis(df, asset_name, save_path=None):
    """
    Create a publication-quality plot for thesis.
    Shows: Price, Regime, Signals, Cumulative Returns, Drawdown
    """
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(5, 1, hspace=0.35, height_ratios=[1.5, 1, 1, 1.5, 1])
    
    # ===== Panel 1: Price with Regimes and Signals =====
    ax1 = fig.add_subplot(gs[0])
    
    # Background coloring by regime
    unique_regimes = df['state_label'].unique()
    for regime in unique_regimes:
        mask = df['state_label'] == regime
        ax1.axvspan(df.index[mask][0], df.index[mask][-1], 
                   alpha=0.15, color=REGIME_COLORS[regime], label=regime)
    
    # Plot price
    ax1.plot(df.index, df['close'], color='black', linewidth=1.5, label='Price', zorder=3)
    
    # Mark entry signals (Buy)
    entries = df[df['entry'] == True]
    ax1.scatter(entries.index, entries['close'], marker='^', color=REGIME_COLORS['High-return (bull-like)'],
               s=150, label='Entry Signal', zorder=5, edgecolors='darkgreen', linewidths=1.5)
    
    # Mark exit signals (Exit)
    exits = df[df['exit'] == True]
    ax1.scatter(exits.index, exits['close'], marker='v', color=REGIME_COLORS['Low-return (bear-like)'],
               s=150, label='Exit Signal', zorder=5, edgecolors='darkred', linewidths=1.5)
    
    ax1.set_ylabel('Price (USD)', fontsize=11, fontweight='bold')
    ax1.set_title(f'{asset_name} - HMM Trading Strategy: Price, Regimes & Trading Signals', 
                 fontsize=13, fontweight='bold', pad=15)
    ax1.legend(loc='upper left', fontsize=9, framealpha=0.95)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_xlim(df.index[0], df.index[-1])
    
    # ===== Panel 2: Hidden States (Regime Probabilities) =====
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    
    for regime in ['High-return (bull-like)', 'Low-return (bear-like)', 'Neutral']:
        if regime in df['state_label'].values:
            regime_data = (df['state_label'] == regime).astype(int)
            ax2.fill_between(df.index, regime_data, alpha=0.6, 
                           color=REGIME_COLORS[regime], label=regime)
    
    ax2.set_ylabel('Regime', fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 1)
    ax2.set_yticks([0, 1])
    ax2.legend(loc='upper right', fontsize=9, ncol=3, framealpha=0.95)
    ax2.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # ===== Panel 3: Trading Signals =====
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    
    # Plot signals as bars
    colors = []
    for sig in df['signal']:
        if sig == 1:
            colors.append(REGIME_COLORS['High-return (bull-like)'])
        elif sig == -1:
            colors.append(REGIME_COLORS['Low-return (bear-like)'])
        else:
            colors.append(REGIME_COLORS['Neutral'])
    
    ax3.bar(df.index, df['signal'], color=colors, alpha=0.6, width=1)
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    ax3.set_ylabel('Position', fontsize=11, fontweight='bold')
    ax3.set_ylim(-1.5, 1.5)
    ax3.set_yticks([-1, 0, 1])
    ax3.set_yticklabels(['SHORT', 'FLAT', 'LONG'])
    ax3.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # ===== Panel 4: Cumulative Returns Comparison =====
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    
    ax4.plot(df.index, df['cum_bh'] * 100, label='Buy & Hold', 
            color='#3498db', linewidth=2, alpha=0.7)
    ax4.plot(df.index, df['cum_strategy'] * 100, label='HMM Strategy',
            color='#2ecc71', linewidth=2, alpha=0.8)
    
    ax4.set_ylabel('Cumulative Return (%)', fontsize=11, fontweight='bold')
    ax4.legend(loc='upper left', fontsize=10, framealpha=0.95)
    ax4.grid(True, alpha=0.3, linestyle='--')
    ax4.axhline(y=100, color='black', linestyle='--', linewidth=0.8, alpha=0.3)
    
    # Shade outperformance
    outperformance = df['cum_strategy'] >= df['cum_bh']
    ax4.fill_between(df.index, df['cum_bh'] * 100, df['cum_strategy'] * 100, 
                    where=outperformance, alpha=0.2, color=REGIME_COLORS['High-return (bull-like)'],
                    label='HMM Outperformance')
    ax4.fill_between(df.index, df['cum_bh'] * 100, df['cum_strategy'] * 100,
                    where=~outperformance, alpha=0.2, color=REGIME_COLORS['Low-return (bear-like)'],
                    label='BH Outperformance')
    
    # ===== Panel 5: Drawdown Comparison =====
    ax5 = fig.add_subplot(gs[4], sharex=ax1)
    
    ax5.plot(df.index, df['bh_drawdown'] * 100, label='Buy & Hold Drawdown',
            color='#3498db', linewidth=1.5, alpha=0.7)
    ax5.plot(df.index, df['strategy_drawdown'] * 100, label='HMM Strategy Drawdown',
            color='#2ecc71', linewidth=1.5, alpha=0.8)
    
    ax5.fill_between(df.index, df['bh_drawdown'] * 100, 0, alpha=0.2, color='#3498db')
    ax5.fill_between(df.index, df['strategy_drawdown'] * 100, 0, alpha=0.2, color='#2ecc71')
    
    ax5.set_ylabel('Drawdown (%)', fontsize=11, fontweight='bold')
    ax5.set_xlabel('Date', fontsize=11, fontweight='bold')
    ax5.legend(loc='lower left', fontsize=10, framealpha=0.95)
    ax5.grid(True, alpha=0.3, linestyle='--')
    ax5.set_ylim(bottom=df[['bh_drawdown', 'strategy_drawdown']].min().min() * 100 * 1.1)
    
    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)
    plt.setp(ax3.get_xticklabels(), visible=False)
    plt.setp(ax4.get_xticklabels(), visible=False)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"   ✓ Saved to {save_path}")
    
    plt.close()


def plot_return_analysis_by_period(df, asset_name, period='M', save_path=None):
    """
    Create period-by-period return comparison (Monthly or Quarterly).
    """
    df_copy = df.copy()
    df_copy.index = pd.to_datetime(df_copy.index) if not isinstance(df_copy.index, pd.DatetimeIndex) else df_copy.index
    
    # Resample returns by period
    bh_periodic = df_copy[['log_return']].resample(period).sum()
    strat_periodic = df_copy[['strategy_return']].resample(period).sum()
    
    bh_periodic['return'] = np.exp(bh_periodic['log_return']) - 1
    strat_periodic['return'] = np.exp(strat_periodic['strategy_return']) - 1
    
    bh_periodic = bh_periodic['return']
    strat_periodic = strat_periodic['return']
    
    # Create comparison dataframe
    comparison_df = pd.DataFrame({
        'Buy & Hold': bh_periodic * 100,
        'HMM Strategy': strat_periodic * 100,
        'Outperformance': (strat_periodic - bh_periodic) * 100
    })
    
    # Plot
    fig, ax = plt.subplots(figsize=(14, 7))
    
    x = np.arange(len(comparison_df))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, comparison_df['Buy & Hold'], width, 
                   label='Buy & Hold', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, comparison_df['HMM Strategy'], width,
                   label='HMM Strategy', color='#2ecc71', alpha=0.8)
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.1f}%', ha='center', va='bottom' if height > 0 else 'top', fontsize=8)
    
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.1f}%', ha='center', va='bottom' if height > 0 else 'top', fontsize=8)
    
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax.set_ylabel(f'{period}-ly Return (%)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Period', fontsize=12, fontweight='bold')
    ax.set_title(f'{asset_name} - {period}-ly Return Comparison: HMM Strategy vs Buy & Hold',
                fontsize=13, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([d.strftime('%Y-%m') for d in comparison_df.index], rotation=45, ha='right')
    ax.legend(fontsize=11, loc='upper left', framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"   ✓ Saved to {save_path}")
    
    plt.close()
    
    return comparison_df


def plot_performance_metrics_table(metrics_list, save_path=None):
    """
    Create a publication-quality performance metrics table for thesis.
    """
    df_metrics = pd.DataFrame(metrics_list)
    
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.axis('off')
    
    # Select key metrics for display
    display_cols = [
        'Sample',
        'BH Return (%)',
        'Strategy Return (%)',
        'Outperformance (%)',
        'BH Ann. Return (%)',
        'Strategy Ann. Return (%)',
        'BH Sharpe',
        'Strategy Sharpe',
        'BH Max DD (%)',
        'Strategy Max DD (%)',
        'Turnover (daily)'
    ]
    
    df_display = df_metrics[display_cols].round(2)
    
    # Create table
    table = ax.table(cellText=df_display.values,
                    colLabels=df_display.columns,
                    cellLoc='center',
                    loc='center',
                    colWidths=[0.12] * len(display_cols))
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2.5)
    
    # Style header
    for i in range(len(display_cols)):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Alternate row colors
    for i in range(1, len(df_display) + 1):
        for j in range(len(display_cols)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#ecf0f1')
            else:
                table[(i, j)].set_facecolor('#ffffff')
    
    plt.title('HMM Trading Strategy Performance Metrics', 
             fontsize=14, fontweight='bold', pad=20)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"   ✓ Saved to {save_path}")
    
    plt.close()


def plot_trades_visualization(trades_df, save_path=None):
    """
    Create a visualization of all trades showing entry/exit and duration.
    """
    if trades_df.empty or len(trades_df) == 0:
        print("   ⚠ No trades to visualize")
        return
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8))
    
    # Trade returns distribution
    trades_df['return_clean'] = trades_df['return'].fillna(0)
    colors = [REGIME_COLORS['High-return (bull-like)'] if r > 0 
             else REGIME_COLORS['Low-return (bear-like)'] for r in trades_df['return_clean']]
    
    ax1.bar(range(len(trades_df)), trades_df['return_clean'], color=colors, alpha=0.7)
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax1.set_ylabel('Trade Return (%)', fontsize=11, fontweight='bold')
    ax1.set_title('Individual Trade Returns', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='--', axis='y')
    
    # Win/loss statistics
    wins = (trades_df['return_clean'] > 0).sum()
    losses = (trades_df['return_clean'] < 0).sum()
    
    stats_text = f"Total Trades: {len(trades_df)}\nWins: {wins} ({wins/len(trades_df)*100:.1f}%)\nLosses: {losses} ({losses/len(trades_df)*100:.1f}%)"
    ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Cumulative trade return
    ax2.plot(np.cumsum(trades_df['return_clean']), marker='o', color='#2ecc71', linewidth=2, markersize=4)
    ax2.fill_between(range(len(trades_df)), np.cumsum(trades_df['return_clean']), 
                    alpha=0.2, color='#2ecc71')
    ax2.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
    ax2.set_ylabel('Cumulative Return (%)', fontsize=11, fontweight='bold')
    ax2.set_xlabel('Trade Number', fontsize=11, fontweight='bold')
    ax2.set_title('Cumulative Trade Performance', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"   ✓ Saved to {save_path}")
    
    plt.close()
