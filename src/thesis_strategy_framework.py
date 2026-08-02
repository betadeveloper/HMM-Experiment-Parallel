"""
SCIENTIFIC HMM-BASED TRADING STRATEGY FRAMEWORK FOR MASTERS THESIS
Modular visualization, period analysis, strategy optimization
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
from itertools import product
import warnings
warnings.filterwarnings('ignore')

# ==================== PROFESSIONAL THESIS COLOR SCHEME ====================
COLORS = {
    'bull': '#27ae60',           # Professional green
    'bear': '#e74c3c',           # Professional red
    'neutral': '#95a5a6',        # Professional gray
    'bh': '#3498db',             # Blue for Buy-and-Hold
    'strategy': '#2ecc71',       # Bright green for strategy
}

# ==================== MODULAR VISUALIZATIONS FOR THESIS ====================

class ThesisVisualizer:
    """Clean, scientific visualizations suitable for thesis publication"""
    
    @staticmethod
    def plot_price_and_regimes(df, asset_name, save_path=None):
        """
        Panel 1: Price chart with regime coloring
        Clean, simple, focused on regime identification
        """
        fig, ax = plt.subplots(figsize=(14, 5))
        
        # Regime backgrounds
        for regime in ['High-return (bull-like)', 'Low-return (bear-like)', 'Neutral']:
            mask = df['state_label'] == regime
            if mask.any():
                ax.axvspan(df.index[mask][0], df.index[mask][-1], 
                          alpha=0.15, color=COLORS.get('bull' if 'High' in regime else 'bear' if 'Low' in regime else 'neutral'))
        
        # Price
        ax.plot(df.index, df['close'], color='black', linewidth=2, label='Close Price')
        ax.set_ylabel('Price (USD)', fontsize=12, fontweight='bold')
        ax.set_title(f'{asset_name} - Price and Regime Identification', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    
    @staticmethod
    def plot_regimes_only(df, asset_name, save_path=None):
        """
        Panel 2: Regime identification (stacked area)
        Shows probability of being in each regime
        """
        fig, ax = plt.subplots(figsize=(14, 4))
        
        # Create binary indicators for each regime
        regimes = ['High-return (bull-like)', 'Low-return (bear-like)', 'Neutral']
        colors = [COLORS['bull'], COLORS['bear'], COLORS['neutral']]
        
        bottom = np.zeros(len(df))
        for regime, color in zip(regimes, colors):
            regime_binary = (df['state_label'] == regime).astype(int)
            ax.fill_between(df.index, bottom, bottom + regime_binary, 
                           label=regime, alpha=0.7, color=color)
            bottom += regime_binary
        
        ax.set_ylabel('Regime', fontsize=12, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_title(f'{asset_name} - Regime Identification Over Time', fontsize=13, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    
    @staticmethod
    def plot_trading_signals(df, asset_name, save_path=None):
        """
        Panel 3: Clear trading signals
        Entry/exit points marked distinctly
        """
        fig, ax = plt.subplots(figsize=(14, 4))
        
        # Price line
        ax.plot(df.index, df['close'], color='black', linewidth=1, alpha=0.3, label='Price')
        
        # Entry signals (much smaller, transparent for clean look)
        entries = df[df['entry'] == True]
        ax.scatter(entries.index, entries['close'], marker='^', color=COLORS['bull'],
                  s=40, label='Entry Signal (BUY)', zorder=5, edgecolors='darkgreen', 
                  linewidths=0.5, alpha=0.8)
        
        # Exit signals (much smaller, transparent for clean look)
        exits = df[df['exit'] == True]
        ax.scatter(exits.index, exits['close'], marker='v', color=COLORS['bear'],
                  s=40, label='Exit Signal (SELL)', zorder=5, edgecolors='darkred', 
                  linewidths=0.5, alpha=0.8)
        
        ax.set_ylabel('Price (USD)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_title(f'{asset_name} - Trading Signals', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10, loc='upper left')
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    
    @staticmethod
    def plot_cumulative_returns(df, asset_name, save_path=None):
        """
        Panel 4: Cumulative returns comparison
        HMM vs Buy-and-Hold with clear separation
        """
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Cumulative returns
        ax.plot(df.index, df['cum_bh'] * 100, label='Buy & Hold',
               color=COLORS['bh'], linewidth=2.5, alpha=0.8)
        ax.plot(df.index, df['cum_strategy'] * 100, label='HMM Strategy',
               color=COLORS['strategy'], linewidth=2.5, alpha=0.8)
        
        # Fill between (outperformance)
        outperformance = df['cum_strategy'] >= df['cum_bh']
        ax.fill_between(df.index, df['cum_bh'] * 100, df['cum_strategy'] * 100,
                       where=outperformance, alpha=0.15, color=COLORS['strategy'],
                       label='Strategy Outperformance')
        ax.fill_between(df.index, df['cum_bh'] * 100, df['cum_strategy'] * 100,
                       where=~outperformance, alpha=0.15, color=COLORS['bear'],
                       label='B&H Outperformance')
        
        ax.axhline(y=100, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
        ax.set_ylabel('Cumulative Return (%, rebased to 100)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_title(f'{asset_name} - Cumulative Returns Comparison', fontsize=13, fontweight='bold')
        ax.legend(fontsize=11, loc='upper left', framealpha=0.95)
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    
    @staticmethod
    def plot_drawdowns(df, asset_name, save_path=None):
        """
        Panel 5: Drawdown comparison
        Shows risk management quality
        """
        fig, ax = plt.subplots(figsize=(14, 4))
        
        ax.fill_between(df.index, df['bh_drawdown'] * 100, 0,
                       alpha=0.5, color=COLORS['bh'], label='Buy & Hold')
        ax.fill_between(df.index, df['strategy_drawdown'] * 100, 0,
                       alpha=0.5, color=COLORS['strategy'], label='HMM Strategy')
        
        ax.plot(df.index, df['bh_drawdown'] * 100, color=COLORS['bh'], linewidth=1.5)
        ax.plot(df.index, df['strategy_drawdown'] * 100, color=COLORS['strategy'], linewidth=1.5)
        
        ax.set_ylabel('Drawdown (%)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_title(f'{asset_name} - Drawdown Analysis', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=min(df[['bh_drawdown', 'strategy_drawdown']].min().min() * 100 * 1.2, -1))
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
    
    @staticmethod
    def plot_period_returns(df, asset_name, period='Q', save_path=None):
        """
        Panel 6: Period-by-period returns (Quarterly or Monthly)
        Shows consistency of alpha generation
        """
        df_copy = df.copy()
        df_copy.index = pd.to_datetime(df_copy.index) if not isinstance(df_copy.index, pd.DatetimeIndex) else df_copy.index
        
        # Resample
        bh_period = df_copy[['log_return']].resample(period).sum()
        strat_period = df_copy[['strategy_return']].resample(period).sum()
        
        bh_returns = (np.exp(bh_period['log_return']) - 1) * 100
        strat_returns = (np.exp(strat_period['strategy_return']) - 1) * 100
        
        fig, ax = plt.subplots(figsize=(14, 5))
        
        x = np.arange(len(bh_returns))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, bh_returns, width, label='Buy & Hold',
                      color=COLORS['bh'], alpha=0.8, edgecolor='black', linewidth=0.5)
        bars2 = ax.bar(x + width/2, strat_returns, width, label='HMM Strategy',
                      color=COLORS['strategy'], alpha=0.8, edgecolor='black', linewidth=0.5)
        
        # Labels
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
        ax.set_title(f'{asset_name} - {period}-ly Return Comparison', fontsize=13, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([d.strftime('%Y-Q%q' if period == 'Q' else '%Y-%m') 
                            for d in bh_returns.index], rotation=45, ha='right')
        ax.legend(fontsize=11, loc='upper left')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        return pd.DataFrame({'Buy & Hold': bh_returns, 'HMM Strategy': strat_returns})


# ==================== STRATEGY PARAMETER OPTIMIZATION ====================

class StrategyOptimizer:
    """
    Test different strategy parameters and create comprehensive results table
    """
    
    def __init__(self, df, return_col='log_return', state_col='state_label'):
        self.df = df.copy()
        self.return_col = return_col
        self.state_col = state_col
    
    def test_entry_exit_rules(self):
        """
        Test different entry/exit rule combinations
        """
        results = []
        
        # Different entry/exit rules
        rules = [
            {
                'name': 'Bull Entry/Bull Exit',
                'entry_regimes': ['High-return (bull-like)'],
                'exit_regimes': ['Low-return (bear-like)', 'Neutral'],
                'description': 'Enter in Bull, Exit in Bear/Neutral'
            },
            {
                'name': 'Bull Entry/Bear Exit',
                'entry_regimes': ['High-return (bull-like)'],
                'exit_regimes': ['Low-return (bear-like)'],
                'description': 'Enter in Bull, Exit only in Bear'
            },
            {
                'name': 'Bull+Neutral Entry/Exit',
                'entry_regimes': ['High-return (bull-like)', 'Neutral'],
                'exit_regimes': ['Low-return (bear-like)'],
                'description': 'Enter in Bull/Neutral, Exit in Bear'
            },
        ]
        
        for rule in rules:
            df_test = self.df.copy()
            
            # Generate signals based on rule
            df_test['signal'] = 0
            df_test.loc[df_test[self.state_col].shift(1).isin(rule['entry_regimes']), 'signal'] = 1
            df_test.loc[df_test[self.state_col].shift(1).isin(rule['exit_regimes']), 'signal'] = 0
            
            # Backtest
            metrics = self._calculate_metrics(df_test)
            metrics['Rule'] = rule['name']
            metrics['Description'] = rule['description']
            
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def test_position_sizing(self):
        """
        Test different position sizing strategies
        """
        results = []
        
        sizing_rules = [
            {'name': 'Full Position (1.0)', 'factor': 1.0},
            {'name': '75% Position (0.75)', 'factor': 0.75},
            {'name': '50% Position (0.5)', 'factor': 0.5},
            {'name': 'Vol-Weighted', 'factor': 'vol'},
        ]
        
        for sizing in sizing_rules:
            df_test = self.df.copy()
            
            # Base signals
            df_test['base_signal'] = 0
            df_test.loc[df_test[self.state_col].shift(1) == 'High-return (bull-like)', 'base_signal'] = 1
            df_test.loc[df_test[self.state_col].shift(1) == 'Low-return (bear-like)', 'base_signal'] = -0.5
            
            # Apply sizing
            if sizing['factor'] == 'vol':
                vol_percentile = df_test['rolling_vol'].rank(pct=True)
                df_test['signal'] = df_test['base_signal'] * (1 - vol_percentile)
            else:
                df_test['signal'] = df_test['base_signal'] * sizing['factor']
            
            metrics = self._calculate_metrics(df_test)
            metrics['Sizing'] = sizing['name']
            
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def _calculate_metrics(self, df_test, transaction_cost=0.0015, slippage=0.0005):
        """
        Calculate comprehensive metrics for a strategy
        """
        df_test = df_test.copy()
        
        # Positions and costs
        df_test['prev_position'] = df_test['signal'].shift(1).fillna(0)
        df_test['trades'] = (df_test['signal'] != df_test['prev_position']).astype(int)
        df_test['costs'] = df_test['trades'] * (transaction_cost + slippage)
        
        # Returns
        df_test['strategy_return'] = df_test['signal'] * df_test[self.return_col] - df_test['costs']
        
        # Metrics
        bh_cum = np.exp(df_test[self.return_col].cumsum())
        strat_cum = np.exp(df_test['strategy_return'].cumsum())
        
        bh_total = (bh_cum.iloc[-1] - 1) * 100
        strat_total = (strat_cum.iloc[-1] - 1) * 100
        
        n_days = len(df_test)
        bh_ann = (1 + bh_total/100) ** (365.25 / n_days) - 1
        strat_ann = (1 + strat_total/100) ** (365.25 / n_days) - 1
        
        bh_vol = df_test[self.return_col].std() * np.sqrt(365.25)
        strat_vol = df_test['strategy_return'].std() * np.sqrt(365.25)
        
        bh_sharpe = bh_ann / bh_vol if bh_vol > 0 else 0
        strat_sharpe = strat_ann / strat_vol if strat_vol > 0 else 0
        
        bh_wins = (df_test[self.return_col] > 0).sum()
        strat_wins = (df_test['strategy_return'] > 0).sum()
        
        return {
            'Total Return BH (%)': bh_total,
            'Total Return Strategy (%)': strat_total,
            'Excess Return (%)': strat_total - bh_total,
            'Annualized Return BH (%)': bh_ann * 100,
            'Annualized Return Strategy (%)': strat_ann * 100,
            'Sharpe Ratio BH': bh_sharpe,
            'Sharpe Ratio Strategy': strat_sharpe,
            'Win Rate BH (%)': (bh_wins / n_days) * 100,
            'Win Rate Strategy (%)': (strat_wins / n_days) * 100,
            'Number of Trades': df_test['trades'].sum(),
            'Daily Turnover': df_test['trades'].sum() / n_days,
        }


# ==================== THESIS SUMMARY TABLE ====================

def create_thesis_performance_table(results_dict, save_path=None):
    """
    Create comprehensive performance table suitable for thesis
    
    Args:
        results_dict: Dictionary with asset names as keys, metrics dfs as values
    """
    
    summary_data = []
    
    for asset_name, metrics in results_dict.items():
        # Full sample metrics
        full_metrics = metrics.get('full', {})
        oos_metrics = metrics.get('oos', {})
        
        summary_data.append({
            'Asset': asset_name,
            'Period': 'Full Sample',
            'B&H Return (%)': full_metrics.get('BH Total Return (%)', 0),
            'Strategy Return (%)': full_metrics.get('Strategy Total Return (%)', 0),
            'Excess Return (%)': full_metrics.get('Excess Return (%)', 0),
            'B&H Sharpe': full_metrics.get('BH Sharpe', 0),
            'Strategy Sharpe': full_metrics.get('Strategy Sharpe', 0),
            'Trades': full_metrics.get('Number of Trades', 0),
            'Win Rate Strategy (%)': full_metrics.get('Win Rate Strategy (%)', 0),
        })
        
        summary_data.append({
            'Asset': asset_name,
            'Period': 'Out-of-Sample',
            'B&H Return (%)': oos_metrics.get('BH Total Return (%)', 0),
            'Strategy Return (%)': oos_metrics.get('Strategy Total Return (%)', 0),
            'Excess Return (%)': oos_metrics.get('Excess Return (%)', 0),
            'B&H Sharpe': oos_metrics.get('BH Sharpe', 0),
            'Strategy Sharpe': oos_metrics.get('Strategy Sharpe', 0),
            'Trades': oos_metrics.get('Number of Trades', 0),
            'Win Rate Strategy (%)': oos_metrics.get('Win Rate Strategy (%)', 0),
        })
    
    df_summary = pd.DataFrame(summary_data)
    
    # Format for publication
    for col in ['B&H Return (%)', 'Strategy Return (%)', 'Excess Return (%)',
                'B&H Sharpe', 'Strategy Sharpe', 'Win Rate Strategy (%)']:
        df_summary[col] = df_summary[col].round(2)
    
    df_summary['Trades'] = df_summary['Trades'].astype(int)
    
    if save_path:
        df_summary.to_csv(save_path, index=False)
        # Also create LaTeX table
        latex_table = df_summary.to_latex(index=False)
        latex_path = save_path.replace('.csv', '.tex')
        with open(latex_path, 'w') as f:
            f.write(latex_table)
    
    return df_summary
