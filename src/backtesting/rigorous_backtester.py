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
    """
    Configuration for the single ex ante HMM trading strategy.
    
    This strategy is defined ex ante based on scientific criteria:
    - Regime mapping is frozen from training data (no test-period re-labeling)
    - Position rules are predetermined based on regime expected returns
    - Trading uses only information available at t-1 for decisions at t
    - No optimization on test data or researcher degrees-of-freedom
    
    Strategy Rules:
    - Bull regime (positive expected return): LONG position (+1)
    - Neutral regime (near-zero expected return): FLAT position (0)
    - Bear regime (negative expected return): FLAT position (0)
    
    Rationale: This is a conservative strategy that avoids shorting crypto
    and focuses on regime identification for long-only positioning.
    """
    bull_position: float = 1.0      # Position size during bull regime
    neutral_position: float = 0.0    # Position size during neutral regime
    bear_position: float = 0.0      # Position size during bear regime
    transaction_cost_bps: float = 15.0  # Transaction cost in basis points
    slippage_bps: float = 5.0           # Slippage in basis points
    
    # Note: Posterior probabilities and thresholds are DISABLED to prevent
    # researcher degrees-of-freedom. The strategy uses hard state labels only,
    # which are computed from training data and frozen for test period.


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
        # Transaction cost: 15 bps = 0.0015 (0.15%)
        # Slippage: 5 bps = 0.0005 (0.05%)
        # Total: 20 bps = 0.002 (0.2%)
        self.transaction_cost = config.transaction_cost_bps / 10000.0  # Convert bps to decimal
        self.slippage = config.slippage_bps / 10000.0
        
        print(f"Transaction cost: {self.transaction_cost:.6f} ({config.transaction_cost_bps} bps)")
        print(f"Slippage: {self.slippage:.6f} ({config.slippage_bps} bps)")
        print(f"Total cost per trade: {self.transaction_cost + self.slippage:.6f}")
        
    def generate_signals(self, 
                        df: pd.DataFrame, 
                        state_col: str = 'state',
                        state_labels: Optional[Dict[int, str]] = None) -> pd.DataFrame:
        """
        Generate trading signals using the single ex ante HMM strategy.
        
        CRITICAL METHODOLOGICAL REQUIREMENTS:
        1. State labels must be frozen from training data (never re-labeled using test data)
        2. Trading signals use only information available at t-1 for decisions at t
        3. No posterior probabilities or thresholds (prevents researcher degrees-of-freedom)
        4. Hard state labels only, mapped using frozen training-based regime classification
        
        Strategy Rules (Ex Ante Defined):
        - Bull regime (positive expected return): LONG position (+1)
        - Neutral regime (near-zero expected return): FLAT position (0)
        - Bear regime (negative expected return): FLAT position (0)
        
        Mathematical Formulation:
        Position at time t: w_t = f(S_{t-1})
        where S_{t-1} is the regime state at time t-1 (computed from frozen mapping)
        
        Trading return: r_{p,t} = w_{t-1} * r_t - c * |w_t - w_{t-1}|
        where c is transaction cost (fee + slippage)
        
        Args:
            df: DataFrame with regime information
            state_col: Column name for hard state labels (from frozen mapping)
            state_labels: Dictionary mapping state numbers to regime labels 
                         (MUST be frozen from training data, not re-computed on test data)
            
        Returns:
            DataFrame with signals and positions using proper lag enforcement
        """
        df = df.copy()
        
        # Validate that state_labels are provided (frozen from training data)
        if state_labels is None:
            raise ValueError(
                "state_labels must be provided and must be frozen from training data. "
                "Do not re-compute state labels using test period data as this introduces "
                "look-ahead bias. Use the frozen_state_mapping.json file saved during training."
            )
        
        # Map state labels to positions based on frozen regime classification
        # This mapping is determined from training data and NEVER updated
        # Create label mapping based on state interpretation
        label_mapping = {}
        
        # Try to interpret state labels and assign positions
        # Priority 1: Look for explicit bull/bear/neutral keywords
        bull_states = []
        for state, label in state_labels.items():
            if 'bull' in label.lower():
                bull_states.append(state)
            elif 'bear' in label.lower():
                label_mapping[state] = self.config.bear_position
            elif 'neutral' in label.lower():
                label_mapping[state] = self.config.neutral_position
        
        # Priority 2: Look for highest/lowest keywords in generic labels
        if not bull_states:
            highest_state = None
            for state, label in state_labels.items():
                if 'highest' in label.lower() or 'high' in label.lower():
                    highest_state = state
                    break
            
            if highest_state is not None:
                label_mapping[highest_state] = self.config.bull_position
                # All other states get neutral position
                for state in state_labels.keys():
                    if state != highest_state:
                        label_mapping[state] = self.config.neutral_position
            else:
                # Priority 3: If no clear interpretation, assign first state as bull
                # This is a fallback to ensure some trading activity
                first_state = list(state_labels.keys())[0]
                label_mapping[first_state] = self.config.bull_position
                for state in state_labels.keys():
                    if state != first_state:
                        label_mapping[state] = self.config.neutral_position
        else:
            # Map bull states to long position
            for state in bull_states:
                label_mapping[state] = self.config.bull_position
        
        # Ensure all states have a mapping
        for state in state_labels.keys():
            if state not in label_mapping:
                label_mapping[state] = self.config.neutral_position
        
        print(f"Signal mapping: {label_mapping}")
        
        # CRITICAL: Use t-1 state for decision at time t
        # shift(1) ensures we use yesterday's regime for today's decision
        # This prevents look-ahead bias
        # Position at t earns return from t to t+1
        df['position'] = df[state_col].shift(1).map(label_mapping).fillna(0.0)
        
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
        
        # Calculate transaction costs (only on trades, in simple return terms)
        # Transaction cost is 20 bps = 0.002 = 0.2%
        df['transaction_cost'] = df['trade'] * (self.transaction_cost + self.slippage)
        
        # Calculate strategy returns
        # CRITICAL EXECUTION ASSUMPTION:
        # Signal generated after day t close → trade at day t+1 open
        # Position w_t is established at day t+1 open using open price
        # Position w_t earns return from day t+1 close to day t+2 close
        # This is standard practice for daily frequency backtesting
        
        # CRITICAL FIX: Convert log returns to simple returns before applying position
        # Log returns: r_t = ln(P_t/P_{t-1})
        # Simple returns: R_t = exp(r_t) - 1 = P_t/P_{t-1} - 1
        # Strategy return: r_strategy = position * R_t - transaction_cost
        df['simple_return'] = np.exp(df[return_col]) - 1
        df['strategy_return'] = df['position'] * df['simple_return'] - df['transaction_cost']
        
        # Convert strategy simple returns back to log returns for cumulative calculation
        # Avoid log(0) or log(negative) errors
        df['strategy_return_log'] = np.log(1 + df['strategy_return'].clip(lower=-0.99))
        
        # Cumulative returns (using log returns for proper compounding)
        df['cumulative_return'] = df['strategy_return_log'].cumsum()
        df['cumulative_return_pct'] = np.exp(df['cumulative_return']) - 1
        
        # Buy & hold benchmark (using log returns)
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
        
        # Strategy metrics (using log returns for proper annualization)
        total_return = df['cumulative_return_pct'].iloc[-1]
        annual_return = df['strategy_return_log'].mean() * annual_factor
        volatility = df['strategy_return_log'].std() * np.sqrt(annual_factor)
        
        # CAGR (Compound Annual Growth Rate)
        # Formula: CAGR = (1 + total_return)^(365/T) - 1
        # Allows comparison across different time periods
        n_days = len(df)
        cagr = (1 + total_return) ** (365 / n_days) - 1 if n_days > 0 else 0
        
        sharpe = annual_return / volatility if volatility > 0 else 0
        
        # Sortino (downside deviation)
        downside_returns = df['strategy_return_log'][df['strategy_return_log'] < 0]
        downside_deviation = downside_returns.std() * np.sqrt(annual_factor) if len(downside_returns) > 0 else 0
        sortino = annual_return / downside_deviation if downside_deviation > 0 else 0
        
        # Max drawdown
        max_drawdown = df['drawdown'].min()
        
        # Calmar Ratio: CAGR / |Max Drawdown|
        # Particularly appropriate for regime strategies
        calmar = cagr / abs(max_drawdown) if max_drawdown != 0 else 0
        
        # Win rate (based on simple returns)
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
        
        # Benchmark CAGR
        bh_cagr = (1 + bh_total_return) ** (365 / n_days) - 1 if n_days > 0 else 0
        
        # Alpha
        alpha = annual_return - bh_annual_return
        
        return {
            'total_return_pct': total_return * 100,
            'annual_return_pct': annual_return * 100,
            'cagr_pct': cagr * 100,
            'volatility_pct': volatility * 100,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'calmar_ratio': calmar,
            'max_drawdown_pct': max_drawdown * 100,
            'win_rate': win_rate,
            'turnover': turnover,
            'bh_total_return_pct': bh_total_return * 100,
            'bh_annual_return_pct': bh_annual_return * 100,
            'bh_cagr_pct': bh_cagr * 100,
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
                'transaction_cost_bps': self.config.transaction_cost_bps,
                'slippage_bps': self.config.slippage_bps,
                'strategy_type': 'single_ex_ante_hmm',
                'state_labeling': 'frozen_from_training',
                'methodology': 'no_researcher_degrees_of_freedom'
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
