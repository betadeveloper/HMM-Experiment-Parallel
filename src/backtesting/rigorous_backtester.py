#!/usr/bin/env python3
"""
Rigorous Backtesting Module for Thesis-Grade Trading Evaluation

This module provides a comprehensive backtesting engine with:
- Proper signal lag enforcement (t-1 regime for t+1 trading)
- Transaction costs and slippage
- Comprehensive performance metrics
- Trade entry/exit tracking
- Drawdown analysis
- Benchmark comparison
- Systematic artifact saving
- Trading performance visualization
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import json
import matplotlib.pyplot as plt


@dataclass
class StrategyConfig:
    """Configuration for trading strategy logic."""
    bull_position: float = 1.0      # Position size during bull regime
    neutral_position: float = 0.0    # Position size during neutral regime
    bear_position: float = 0.0      # Position size during bear regime
    bull_threshold: float = 0.6     # Minimum bull probability for long
    bear_threshold: float = 0.6     # Minimum bear probability for short/flat
    use_posterior: bool = False     # Use posterior probabilities instead of hard states
    transaction_cost_bps: float = 15.0  # Transaction cost in basis points
    slippage_bps: float = 5.0           # Slippage in basis points


@dataclass
class BacktestResults:
    """Container for backtest results."""
    positions: pd.Series
    trades: pd.DataFrame
    returns: pd.Series
    cumulative_returns: pd.Series
    drawdown: pd.Series
    metrics: Dict[str, float]
    benchmark_returns: pd.Series
    benchmark_cumulative: pd.Series


class RigorousBacktester:
    """
    Thesis-grade backtesting engine with proper signal lag and comprehensive metrics.
    """
    
    def __init__(self, config: StrategyConfig):
        """
        Initialize backtester with strategy configuration.
        
        Args:
            config: StrategyConfig object with trading parameters
        """
        self.config = config
        self.transaction_cost = config.transaction_cost_bps / 10000.0  # Convert bps to decimal
        self.slippage = config.slippage_bps / 10000.0
        
    def generate_signals(self, 
                        df: pd.DataFrame, 
                        state_col: str = 'state',
                        state_labels: Optional[Dict[int, str]] = None,
                        posterior_cols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Generate trading signals with proper signal lag enforcement.
        
        Critical: Uses regime at time t-1 to trade at time t+1.
        This ensures no look-ahead bias.
        
        Args:
            df: DataFrame with regime information
            state_col: Column name for hard state labels
            state_labels: Dictionary mapping state numbers to regime labels (e.g., {0: "Bull", 1: "Neutral", 2: "Bear"})
            posterior_cols: List of columns for posterior probabilities
            
        Returns:
            DataFrame with signals column
        """
        df = df.copy()
        
        if self.config.use_posterior and posterior_cols:
            # Use posterior probabilities for signal generation
            # Assume posterior_cols are ordered: [bull_prob, neutral_prob, bear_prob]
            bull_prob = df[posterior_cols[0]].shift(1)  # t-1 probability
            bear_prob = df[posterior_cols[2]].shift(1)  # t-1 probability
            
            # Generate signals based on probability thresholds
            df['signal'] = 0.0
            df.loc[bull_prob >= self.config.bull_threshold, 'signal'] = self.config.bull_position
            df.loc[bear_prob >= self.config.bear_threshold, 'signal'] = self.config.bear_position
            # Neutral position if neither threshold met
        else:
            # Use hard state labels with proper lag
            # Use dynamic state labels if provided, otherwise use default mapping
            if state_labels:
                # Map state labels to positions based on regime type
                label_mapping = {}
                for state, label in state_labels.items():
                    if 'bull' in label.lower() and 'strong' not in label.lower():
                        label_mapping[state] = self.config.bull_position
                    elif 'bear' in label.lower() and 'strong' not in label.lower():
                        label_mapping[state] = self.config.bear_position
                    elif 'strong bear' in label.lower():
                        label_mapping[state] = self.config.bear_position
                    elif 'strong bull' in label.lower():
                        label_mapping[state] = self.config.bull_position
                    else:  # neutral
                        label_mapping[state] = self.config.neutral_position
                
                # Critical: Use t-1 state for t+1 trading
                # shift(1) ensures we use yesterday's regime for today's decision
                df['signal'] = df[state_col].shift(1).map(label_mapping).fillna(0.0)
            else:
                # Fallback to default mapping (less accurate)
                state_mapping = {
                    0: self.config.bull_position,      # Assuming state 0 = bull
                    1: self.config.neutral_position,    # Assuming state 1 = neutral
                    2: self.config.bear_position       # Assuming state 2 = bear
                }
                
                # Critical: Use t-1 state for t+1 trading
                # shift(1) ensures we use yesterday's regime for today's decision
                df['signal'] = df[state_col].shift(1).map(state_mapping).fillna(0.0)
        
        # Additional lag: signal at t applies to position at t+1
        # This ensures we earn return from t+1 onward
        df['position'] = df['signal'].shift(1).fillna(0.0)
        
        return df
    
    def run_backtest(self, 
                    df: pd.DataFrame,
                    return_col: str = 'log_return',
                    price_col: str = 'close') -> BacktestResults:
        """
        Run comprehensive backtest with all metrics.
        
        Args:
            df: DataFrame with signals and returns
            return_col: Column name for log returns
            price_col: Column name for price
            
        Returns:
            BacktestResults object with all performance data
        """
        df = df.copy()
        
        # Detect trades (position changes)
        df['prev_position'] = df['position'].shift(1).fillna(0.0)
        df['trade'] = (df['position'] != df['prev_position']).astype(int)
        
        # Calculate transaction costs (only on trades)
        df['transaction_cost'] = df['trade'] * (self.transaction_cost + self.slippage)
        
        # Calculate strategy returns
        # Position at t earns return from t to t+1
        df['strategy_return'] = df['position'] * df[return_col] - df['transaction_cost']
        
        # Cumulative returns
        df['cumulative_return'] = df['strategy_return'].cumsum()
        df['cumulative_return_pct'] = np.exp(df['cumulative_return']) - 1
        
        # Buy & hold benchmark
        df['bh_return'] = df[return_col]
        df['bh_cumulative'] = df['bh_return'].cumsum()
        df['bh_cumulative_pct'] = np.exp(df['bh_cumulative']) - 1
        
        # Drawdown calculation
        df['cumulative_wealth'] = (1 + df['cumulative_return_pct'])
        df['running_max'] = df['cumulative_wealth'].expanding().max()
        df['drawdown'] = (df['cumulative_wealth'] - df['running_max']) / df['running_max']
        
        # Trade log
        trades = self._extract_trade_log(df, price_col)
        
        # Calculate metrics
        metrics = self._calculate_metrics(df)
        
        return BacktestResults(
            positions=df['position'],
            trades=trades,
            returns=df['strategy_return'],
            cumulative_returns=df['cumulative_return_pct'],
            drawdown=df['drawdown'],
            metrics=metrics,
            benchmark_returns=df['bh_return'],
            benchmark_cumulative=df['bh_cumulative_pct']
        )
    
    def _extract_trade_log(self, df: pd.DataFrame, price_col: str) -> pd.DataFrame:
        """
        Extract detailed trade log with entries and exits.
        
        Args:
            df: DataFrame with backtest results
            price_col: Column name for price
            
        Returns:
            DataFrame with trade details
        """
        trades = []
        
        for i in range(1, len(df)):
            if df['position'].iloc[i] != df['position'].iloc[i-1]:
                trade = {
                    'date': df.index[i],
                    'entry_exit': 'entry' if df['position'].iloc[i] > 0 else 'exit',
                    'position': df['position'].iloc[i],
                    'price': df[price_col].iloc[i],
                    'return': df['strategy_return'].iloc[i] if df['position'].iloc[i] > 0 else 0
                }
                trades.append(trade)
        
        return pd.DataFrame(trades)
    
    def _calculate_metrics(self, df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate comprehensive performance metrics.
        
        Args:
            df: DataFrame with backtest results
            
        Returns:
            Dictionary with all metrics
        """
        # Annualization factor (assuming daily data)
        annual_factor = 252
        
        # Strategy metrics
        total_return = df['cumulative_return_pct'].iloc[-1]
        annual_return = df['strategy_return'].mean() * annual_factor
        volatility = df['strategy_return'].std() * np.sqrt(annual_factor)
        
        sharpe = annual_return / volatility if volatility > 0 else 0
        
        # Sortino (downside deviation)
        downside_returns = df['strategy_return'][df['strategy_return'] < 0]
        downside_deviation = downside_returns.std() * np.sqrt(annual_factor) if len(downside_returns) > 0 else 0
        sortino = annual_return / downside_deviation if downside_deviation > 0 else 0
        
        # Max drawdown
        max_drawdown = df['drawdown'].min()
        
        # Win rate
        winning_days = (df['strategy_return'] > 0).sum()
        total_days = len(df)
        win_rate = winning_days / total_days if total_days > 0 else 0
        
        # Turnover
        turnover = df['trade'].sum() / len(df) if len(df) > 0 else 0
        
        # Benchmark metrics
        bh_total_return = df['bh_cumulative_pct'].iloc[-1]
        bh_annual_return = df['bh_return'].mean() * annual_factor
        bh_volatility = df['bh_return'].std() * np.sqrt(annual_factor)
        bh_sharpe = bh_annual_return / bh_volatility if bh_volatility > 0 else 0
        
        # Alpha
        alpha = annual_return - bh_annual_return
        
        return {
            'total_return_pct': total_return * 100,
            'annual_return_pct': annual_return * 100,
            'volatility_pct': volatility * 100,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'max_drawdown_pct': max_drawdown * 100,
            'win_rate': win_rate,
            'turnover': turnover,
            'bh_total_return_pct': bh_total_return * 100,
            'bh_annual_return_pct': bh_annual_return * 100,
            'bh_volatility_pct': bh_volatility * 100,
            'bh_sharpe_ratio': bh_sharpe,
            'alpha_pct': alpha * 100
        }
    
    def save_artifacts(self, 
                      results: BacktestResults,
                      output_dir: Path,
                      asset_name: str,
                      experiment_name: str = "backtest"):
        """
        Save all experiment artifacts systematically.
        
        Args:
            results: BacktestResults object
            output_dir: Directory to save artifacts
            asset_name: Name of the asset
            experiment_name: Name of the experiment
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save positions
        results.positions.to_csv(output_dir / f"{asset_name}_{experiment_name}_positions.csv")
        
        # Save trades
        results.trades.to_csv(output_dir / f"{asset_name}_{experiment_name}_trades.csv")
        
        # Save returns
        results.returns.to_csv(output_dir / f"{asset_name}_{experiment_name}_returns.csv")
        
        # Save metrics as JSON
        with open(output_dir / f"{asset_name}_{experiment_name}_metrics.json", 'w') as f:
            json.dump(results.metrics, f, indent=2)
        
        # Save config
        with open(output_dir / f"{asset_name}_{experiment_name}_config.json", 'w') as f:
            config_dict = {
                'bull_position': self.config.bull_position,
                'neutral_position': self.config.neutral_position,
                'bear_position': self.config.bear_position,
                'bull_threshold': self.config.bull_threshold,
                'bear_threshold': self.config.bear_threshold,
                'use_posterior': self.config.use_posterior,
                'transaction_cost_bps': self.config.transaction_cost_bps,
                'slippage_bps': self.config.slippage_bps
            }
            json.dump(config_dict, f, indent=2)
        
        print(f"✓ Saved backtest artifacts to {output_dir}")


def plot_trading_performance(results: BacktestResults,
                            df: pd.DataFrame,
                            asset_name: str = "",
                            experiment_name: str = "",
                            save_path: Optional[str] = None):
    """
    Plot trading performance with equity curves, drawdowns, and regime overlay.
    
    Args:
        results: BacktestResults object with performance data
        df: DataFrame with regime information for overlay
        asset_name: Name of the asset
        experiment_name: Name of the experiment
        save_path: Path to save the plot
    """
    fig = plt.figure(figsize=(14, 10))
    
    # Create grid spec
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 1, 1], hspace=0.3)
    
    # Plot 1: Cumulative Returns (Equity Curves)
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(results.cumulative_returns.index, results.cumulative_returns.values * 100,
            label='Strategy', color='#1f77b4', linewidth=2)
    ax1.plot(results.benchmark_cumulative.index, results.benchmark_cumulative.values * 100,
            label='Buy & Hold', color='#7f7f7f', linewidth=2, linestyle='--')
    ax1.set_title(f'{asset_name} - {experiment_name}: Cumulative Returns', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Cumulative Return (%)', fontsize=12)
    ax1.legend(loc='upper left', fontsize=11)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # Plot 2: Drawdown
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.fill_between(results.drawdown.index, results.drawdown.values * 100, 0,
                    color='#d62728', alpha=0.3)
    ax2.plot(results.drawdown.index, results.drawdown.values * 100,
            color='#d62728', linewidth=1)
    ax2.set_title('Drawdown', fontsize=12)
    ax2.set_ylabel('Drawdown (%)', fontsize=11)
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    # Plot 3: Regime Overlay (if available)
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    if 'state_label' in df.columns:
        # Create numeric regime values for plotting
        regime_map = {'High-return (bull-like)': 2, 'Neutral': 1, 'Low-return (bear-like)': 0}
        df_regime = df.copy()
        df_regime['regime_numeric'] = df_regime['state_label'].map(regime_map)
        
        # Plot regime as step plot
        ax3.step(df_regime.index, df_regime['regime_numeric'], where='post',
                linewidth=1.5, color='#2ca02c', alpha=0.7)
        ax3.set_yticks([0, 1, 2])
        ax3.set_yticklabels(['Bear', 'Neutral', 'Bull'], fontsize=10)
        ax3.set_title('Regime Overlay', fontsize=12)
        ax3.set_ylabel('Regime', fontsize=11)
        ax3.grid(True, linestyle=':', alpha=0.6)
    else:
        ax3.text(0.5, 0.5, 'Regime data not available',
                ha='center', va='center', transform=ax3.transAxes,
                fontsize=12, style='italic')
        ax3.set_title('Regime Overlay', fontsize=12)
    
    # Format x-axis
    for ax in [ax1, ax2, ax3]:
        ax.tick_params(axis='x', labelsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved trading performance plot to {save_path}")
    
    plt.close()


def create_regime_mapping_from_training(df_train: pd.DataFrame, 
                                        state_col: str = 'state',
                                        return_col: str = 'log_return') -> Dict[int, str]:
    """
    Create state-to-regime mapping from training data only.
    This ensures no look-ahead bias in regime labeling.
    
    Args:
        df_train: Training data
        state_col: Column name for state labels
        return_col: Column name for returns
        
    Returns:
        Dictionary mapping state numbers to regime labels
    """
    # Calculate mean return for each state
    state_returns = df_train.groupby(state_col)[return_col].mean()
    
    # Order states by mean return
    ordered_states = state_returns.sort_values(ascending=False).index.tolist()
    
    # Map to regime labels
    mapping = {
        ordered_states[0]: 'High-return (bull-like)',
        ordered_states[1]: 'Neutral',
        ordered_states[2]: 'Low-return (bear-like)'
    }
    
    return mapping
