from __future__ import annotations

"""
Generate thesis-ready visualizations for the Fixed HMM baseline experiment.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


class FixedHMMVisualizer:
    """Generate visualizations for Fixed HMM experiment results."""

    def __init__(self, output_dir: str = "reports/hmm_experiment_hourly_baseline"):
        self.output_dir = Path(output_dir)
        self.result_dir = self.output_dir / "results"
        self.forecast_dir = self.output_dir / "forecasts"
        self.regime_dir = self.output_dir / "regimes"
        self.reporting_dir = self.output_dir / "thesis_reporting"
        self.reporting_dir.mkdir(parents=True, exist_ok=True)

        # Thesis-style colors
        self.colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'tertiary': '#2ca02c',
            'quaternary': '#d62728',
            'gray': '#7f7f7f',
        }

    def load_results(self) -> Dict:
        """Load all Fixed HMM experiment results."""
        results = {}

        # Load restart results
        restart_file = self.result_dir / "baseline_restarts.csv"
        if restart_file.exists():
            results['restarts'] = pd.read_csv(restart_file)

        # Load selected model info
        selected_file = self.result_dir / "selected_baseline_model.json"
        if selected_file.exists():
            with open(selected_file) as f:
                results['selected_model'] = json.load(f)

        # Load state characteristics
        state_file = self.result_dir / "state_means.csv"
        if state_file.exists():
            results['state_means'] = pd.read_csv(state_file)

        # Load transition matrix
        trans_file = self.result_dir / "transition_matrix.csv"
        if trans_file.exists():
            results['transition_matrix'] = pd.read_csv(trans_file, index_col=0)

        # Load test forecasts
        forecasts = {}
        for asset in ["BTC-USD", "ETH-USD", "LTC-USD"]:
            forecast_file = self.forecast_dir / f"{asset}_test_forecasts.csv"
            if forecast_file.exists():
                forecasts[asset] = pd.read_csv(forecast_file)
        results['forecasts'] = forecasts

        return results

    def generate_restart_analysis(self, results: Dict) -> Optional[Path]:
        """Generate restart analysis visualization."""
        if 'restarts' not in results:
            print("⚠️ Restart data not found")
            return None

        df = results['restarts']

        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Fixed HMM Restart Analysis', fontsize=14, fontweight='bold')

        # Plot 1: BIC by Restart
        ax1 = axes[0, 0]
        ax1.plot(df['restart'], df['BIC'], 'o-', color=self.colors['primary'], linewidth=2, markersize=8)
        ax1.set_xlabel('Restart')
        ax1.set_ylabel('BIC')
        ax1.set_title('BIC by Restart')
        ax1.grid(True, alpha=0.3)

        # Highlight best restart
        best_idx = df['BIC'].idxmin()
        ax1.axhline(y=df.loc[best_idx, 'BIC'], color='red', linestyle='--', alpha=0.5, label='Best BIC')
        ax1.legend()

        # Plot 2: Validation RMSE by Restart
        ax2 = axes[0, 1]
        ax2.plot(df['restart'], df['validation_RMSE'], 'o-', color=self.colors['secondary'], linewidth=2, markersize=8)
        ax2.set_xlabel('Restart')
        ax2.set_ylabel('Validation RMSE')
        ax2.set_title('Validation RMSE by Restart')
        ax2.grid(True, alpha=0.3)

        # Plot 3: Convergence by Restart
        ax3 = axes[1, 0]
        converged = df['converged'].astype(int)
        ax3.bar(df['restart'], converged, color=self.colors['tertiary'], alpha=0.7)
        ax3.set_xlabel('Restart')
        ax3.set_ylabel('Converged (1=Yes, 0=No)')
        ax3.set_title('Convergence by Restart')
        ax3.set_ylim(-0.1, 1.1)
        ax3.grid(axis='y', alpha=0.3)

        # Plot 4: Iterations by Restart
        ax4 = axes[1, 1]
        ax4.plot(df['restart'], df['iterations'], 'o-', color=self.colors['quaternary'], linewidth=2, markersize=8)
        ax4.set_xlabel('Restart')
        ax4.set_ylabel('Iterations')
        ax4.set_title('EM Iterations by Restart')
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        output_file = self.reporting_dir / "fixed_hmm_restart_analysis.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved Fixed HMM restart analysis to {output_file}")
        return output_file

    def generate_state_characteristics(self, results: Dict) -> Optional[Path]:
        """Generate state characteristics visualization."""
        if 'state_means' not in results:
            print("⚠️ State means data not found")
            return None

        df = results['state_means']

        # State means are the emission means for each state
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Fixed HMM State Characteristics', fontsize=14, fontweight='bold')

        # Plot 1: Log Return Mean by State
        ax1 = axes[0, 0]
        states = df.index
        log_returns = df['log_return']
        bars = ax1.bar(states, log_returns, color=self.colors['primary'], alpha=0.7)
        ax1.set_xlabel('State')
        ax1.set_ylabel('Log Return Mean')
        ax1.set_title('Log Return Mean by State')
        ax1.grid(axis='y', alpha=0.3)
        ax1.axhline(y=0, color='black', linestyle='-', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)

        # Plot 2: Range % Mean by State
        ax2 = axes[0, 1]
        range_pcts = df['range_pct']
        bars = ax2.bar(states, range_pcts, color=self.colors['secondary'], alpha=0.7)
        ax2.set_xlabel('State')
        ax2.set_ylabel('Range % Mean')
        ax2.set_title('Range % Mean by State')
        ax2.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom', fontsize=8)

        # Plot 3: Vol Change Mean by State
        ax3 = axes[1, 0]
        vol_changes = df['vol_change']
        bars = ax3.bar(states, vol_changes, color=self.colors['tertiary'], alpha=0.7)
        ax3.set_xlabel('State')
        ax3.set_ylabel('Vol Change Mean')
        ax3.set_title('Vol Change Mean by State')
        ax3.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)

        # Plot 4: Rolling Vol Mean by State
        ax4 = axes[1, 1]
        rolling_vols = df['rolling_vol']
        bars = ax4.bar(states, rolling_vols, color=self.colors['quaternary'], alpha=0.7)
        ax4.set_xlabel('State')
        ax4.set_ylabel('Rolling Vol Mean')
        ax4.set_title('Rolling Vol Mean by State')
        ax4.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()

        output_file = self.reporting_dir / "fixed_hmm_state_characteristics.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved Fixed HMM state characteristics to {output_file}")
        return output_file

    def generate_transition_matrix_heatmap(self, results: Dict) -> Optional[Path]:
        """Generate transition matrix heatmap."""
        if 'transition_matrix' not in results:
            print("⚠️ Transition matrix data not found")
            return None

        df = results['transition_matrix']

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(df.values, cmap='Blues', aspect='auto', vmin=0, vmax=1)

        # Set ticks
        ax.set_xticks(np.arange(len(df.columns)))
        ax.set_yticks(np.arange(len(df.index)))
        ax.set_xticklabels(df.columns)
        ax.set_yticklabels(df.index)
        ax.set_xlabel('To State')
        ax.set_ylabel('From State')
        ax.set_title('Fixed HMM Transition Matrix')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Transition Probability')

        # Add text annotations
        for i in range(len(df.index)):
            for j in range(len(df.columns)):
                text = ax.text(j, i, f'{df.iloc[i, j]:.3f}',
                              ha="center", va="center", color="black" if df.iloc[i, j] < 0.5 else "white", fontsize=8)

        plt.tight_layout()

        output_file = self.reporting_dir / "fixed_hmm_transition_matrix.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved Fixed HMM transition matrix to {output_file}")
        return output_file

    def generate_forecasting_performance(self, results: Dict) -> Optional[Path]:
        """Generate forecasting performance visualization."""
        if 'forecasts' not in results or not results['forecasts']:
            print("⚠️ Forecast data not found")
            return None

        forecasts = results['forecasts']
        assets = list(forecasts.keys())

        # Calculate metrics for each asset
        metrics_data = []
        for asset in assets:
            df = forecasts[asset]
            predictions = df['predicted_return'].to_numpy()
            actuals = df['actual_return'].to_numpy()

            # Calculate RMSE and MAE
            rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
            mae = np.mean(np.abs(actuals - predictions))

            # Directional accuracy
            pred_sign = np.sign(predictions)
            actual_sign = np.sign(actuals)
            directional_acc = np.mean(pred_sign == actual_sign)

            metrics_data.append({
                'asset': asset,
                'rmse': rmse,
                'mae': mae,
                'directional_accuracy': directional_acc
            })

        metrics_df = pd.DataFrame(metrics_data)

        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Plot 1: RMSE and MAE
        x = np.arange(len(metrics_df))
        width = 0.35

        bars1 = ax1.bar(x - width/2, metrics_df['rmse'], width, label='RMSE', color=self.colors['primary'], alpha=0.8)
        bars2 = ax1.bar(x + width/2, metrics_df['mae'], width, label='MAE', color=self.colors['secondary'], alpha=0.8)

        ax1.set_xlabel('Asset')
        ax1.set_ylabel('Error')
        ax1.set_title('Fixed HMM Forecasting Errors by Asset')
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics_df['asset'])
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom', fontsize=8)

        # Plot 2: Directional Accuracy
        bars = ax2.bar(metrics_df['asset'], metrics_df['directional_accuracy'],
                      color=self.colors['tertiary'], alpha=0.8)
        ax2.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random Guess')
        ax2.set_xlabel('Asset')
        ax2.set_ylabel('Directional Accuracy')
        ax2.set_title('Fixed HMM Directional Accuracy by Asset')
        ax2.set_ylim(0, 1)
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()

        output_file = self.reporting_dir / "fixed_hmm_forecasting_performance.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved Fixed HMM forecasting performance to {output_file}")
        return output_file

    def generate_trading_performance(self) -> Optional[Path]:
        """Generate trading performance visualization."""
        # Load trading results
        trading_file = self.output_dir / "trading" / "fixed_hmm_trading_performance_summary.csv"
        if not trading_file.exists():
            print("⚠️ Fixed HMM trading results not found")
            return None

        trading_df = pd.read_csv(trading_file)

        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Plot 1: Strategy vs Buy & Hold Returns
        x = np.arange(len(trading_df))
        width = 0.35

        bars1 = ax1.bar(x - width/2, trading_df['strategy_total_return_pct'], width,
                       label='Fixed HMM Strategy', color=self.colors['primary'], alpha=0.8)
        bars2 = ax1.bar(x + width/2, trading_df['buy_hold_total_return_pct'], width,
                       label='Buy & Hold', color=self.colors['secondary'], alpha=0.8)

        ax1.set_xlabel('Asset')
        ax1.set_ylabel('Return (%)')
        ax1.set_title('Fixed HMM Trading Performance by Asset')
        ax1.set_xticks(x)
        ax1.set_xticklabels(trading_df['asset'])
        ax1.legend()
        ax1.grid(axis='y', alpha=0.3)
        ax1.axhline(y=0, color='black', linestyle='-', alpha=0.3)

        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)
        for bar in bars2:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%', ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)

        # Plot 2: Trading Metrics
        ax2.bar(x - width/2, trading_df['trades'], width, label='Trades', color=self.colors['tertiary'], alpha=0.7)
        ax2.bar(x + width/2, trading_df['exposure_pct'], width, label='Exposure (%)', color=self.colors['quaternary'], alpha=0.7)

        ax2.set_xlabel('Asset')
        ax2.set_ylabel('Value')
        ax2.set_title('Fixed HMM Trading Metrics by Asset')
        ax2.set_xticks(x)
        ax2.set_xticklabels(trading_df['asset'])
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

        plt.tight_layout()

        output_file = self.reporting_dir / "fixed_hmm_trading_performance.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved Fixed HMM trading performance to {output_file}")
        return output_file

    def generate_all_visualizations(self) -> List[Path]:
        """Generate all visualizations."""
        results = self.load_results()
        output_files = []

        # Generate each visualization
        file1 = self.generate_restart_analysis(results)
        if file1:
            output_files.append(file1)

        file2 = self.generate_state_characteristics(results)
        if file2:
            output_files.append(file2)

        file3 = self.generate_transition_matrix_heatmap(results)
        if file3:
            output_files.append(file3)

        file4 = self.generate_forecasting_performance(results)
        if file4:
            output_files.append(file4)

        file5 = self.generate_trading_performance()
        if file5:
            output_files.append(file5)

        return output_files


def main():
    """Main function to generate Fixed HMM visualizations."""
    visualizer = FixedHMMVisualizer()
    output_files = visualizer.generate_all_visualizations()

    print(f"\n{'=' * 80}")
    print("FIXED HMM VISUALIZATIONS COMPLETE")
    print(f"{'=' * 80}")
    print(f"Generated {len(output_files)} visualizations:")
    for file in output_files:
        print(f"  - {file}")


if __name__ == "__main__":
    main()
