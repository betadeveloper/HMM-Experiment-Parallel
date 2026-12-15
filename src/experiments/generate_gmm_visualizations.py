from __future__ import annotations

"""
Generate thesis-ready visualizations for the standard GMM hourly experiment.
Focus on regime identification and component characterization.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


class GMMVisualizer:
    """Generate visualizations for GMM experiment results."""

    def __init__(self, output_dir: str = "reports/gmm_experiment_hourly"):
        self.output_dir = Path(output_dir)
        self.result_dir = self.output_dir / "results"
        self.forecast_dir = self.output_dir / "forecasts"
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
        """Load all GMM experiment results."""
        results = {}

        # Load model selection summary
        summary_file = self.result_dir / "gmm_model_selection_summary.csv"
        if summary_file.exists():
            results['model_selection'] = pd.read_csv(summary_file)

        # Load component statistics
        comp_file = self.result_dir / "gmm_component_statistics.csv"
        if comp_file.exists():
            results['components'] = pd.read_csv(comp_file)

        # Load selected model info
        selected_file = self.result_dir / "selected_gmm_model.json"
        if selected_file.exists():
            with open(selected_file) as f:
                results['selected_model'] = json.load(f)

        # Load persistence data
        persistence_files = {
            'train': self.result_dir / "gmm_train_persistence.csv",
            'validation': self.result_dir / "gmm_validation_persistence.csv",
            'test': self.result_dir / "gmm_test_persistence.csv",
        }
        results['persistence'] = {}
        for split, file in persistence_files.items():
            if file.exists():
                results['persistence'][split] = pd.read_csv(file, index_col=0)

        # Load empirical transitions
        transition_files = {
            'train': self.result_dir / "gmm_train_empirical_transitions.csv",
            'validation': self.result_dir / "gmm_validation_empirical_transitions.csv",
            'test': self.result_dir / "gmm_test_empirical_transitions.csv",
        }
        results['transitions'] = {}
        for split, file in transition_files.items():
            if file.exists():
                results['transitions'][split] = pd.read_csv(file, index_col=0)

        # Load test forecasts
        forecasts = {}
        for asset in ["BTC-USD", "ETH-USD", "LTC-USD"]:
            forecast_file = self.forecast_dir / f"{asset}_test_forecasts.csv"
            if forecast_file.exists():
                forecasts[asset] = pd.read_csv(forecast_file)
        results['forecasts'] = forecasts

        return results

    def generate_model_selection_heatmap(self, results: Dict) -> Optional[Path]:
        """Generate BIC heatmap across GMM search space."""
        if 'model_selection' not in results:
            print("⚠️ Model selection data not found")
            return None

        df = results['model_selection']

        # Pivot for heatmap
        pivot_df = df.pivot(index='n_components', columns='covariance_type', values='BIC')

        # Reorder columns
        cov_order = ['full', 'diag', 'tied', 'spherical']
        pivot_df = pivot_df[cov_order]

        # Configs rejected at the train+validation refit stage: every refit
        # attempt degenerate (see gmm_refit_candidate_stats.csv).
        refit_degenerate = set()
        refit_file = self.result_dir / "gmm_refit_candidate_stats.csv"
        if refit_file.exists():
            refit_df = pd.read_csv(refit_file)
            for (k, c), grp in refit_df.groupby(
                ["n_components", "covariance_type"]
            ):
                if grp["degenerate"].all():
                    refit_degenerate.add((int(k), c))

        # Best (minimum) BIC among degenerate restarts for configs rejected
        # during training selection (see gmm_degenerate_config_restarts.csv).
        # These are shown so every cell carries a number and a color.
        degenerate_bic = {}
        deg_file = self.result_dir / "gmm_degenerate_config_restarts.csv"
        if deg_file.exists():
            deg_df = pd.read_csv(deg_file)
            for (k, c), grp in deg_df.groupby(
                ["n_components", "covariance_type"]
            ):
                degenerate_bic[(int(k), c)] = float(grp["BIC"].min())

        # Display matrix: fill selection-stage NaNs with the degenerate
        # restart BIC so rejected configs still receive a colormap value.
        display = pivot_df.copy()
        comp_vals = pivot_df.index.tolist()
        cov_vals = pivot_df.columns.tolist()
        for i, n_comp in enumerate(comp_vals):
            for j, cov in enumerate(cov_vals):
                if pd.isna(display.iloc[i, j]):
                    fill = degenerate_bic.get((int(n_comp), cov), np.nan)
                    display.iloc[i, j] = fill

        # Create heatmap
        fig, ax = plt.subplots(figsize=(10, 6))
        im = ax.imshow(display.values, cmap='RdYlGn_r', aspect='auto')

        # Set ticks
        ax.set_xticks(np.arange(len(pivot_df.columns)))
        ax.set_yticks(np.arange(len(pivot_df.index)))
        ax.set_xticklabels(pivot_df.columns)
        ax.set_yticklabels(pivot_df.index)
        ax.set_xlabel('Covariance Type')
        ax.set_ylabel('Number of Components')
        ax.set_title('GMM BIC Across Search Space')

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('BIC')

        # Add text annotations: BIC number at the same size for every cell;
        # degenerate status shown in smaller font underneath.
        for i, n_comp in enumerate(comp_vals):
            for j, cov in enumerate(cov_vals):
                value = pivot_df.iloc[i, j]
                shown = display.iloc[i, j]
                bic_txt = f"{shown:,.0f}" if not pd.isna(shown) else "n/a"
                ax.text(j, i, bic_txt,
                        ha="center", va="center", color="black", fontsize=8)
                if pd.isna(value):
                    status = "Degenerate"
                elif (int(n_comp), cov) in refit_degenerate:
                    status = "Degenerate (refit)"
                else:
                    status = None
                if status:
                    ax.text(j, i + 0.22, status,
                            ha="center", va="center", color="black", fontsize=5)

        plt.tight_layout()

        output_file = self.reporting_dir / "gmm_model_selection_bic_heatmap.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved GMM BIC heatmap to {output_file}")
        return output_file

    def generate_component_characteristics(self, results: Dict) -> Optional[Path]:
        """Generate component characteristics visualization."""
        if 'components' not in results:
            print("⚠️ Component data not found")
            return None

        df = results['components']

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('GMM Component Characteristics', fontsize=14, fontweight='bold')

        # Plot 1: Mean Log Return by Component
        ax1 = axes[0, 0]
        bars = ax1.bar(df['component'], df['mean_log_return'], color=self.colors['primary'], alpha=0.7)
        ax1.set_xlabel('Component')
        ax1.set_ylabel('Mean Log Return')
        ax1.set_title('Mean Log Return by Component')
        ax1.grid(axis='y', alpha=0.3)
        ax1.axhline(y=0, color='black', linestyle='-', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)

        # Plot 2: Return Volatility by Component
        ax2 = axes[0, 1]
        bars = ax2.bar(df['component'], df['std_log_return'], color=self.colors['secondary'], alpha=0.7)
        ax2.set_xlabel('Component')
        ax2.set_ylabel('Return Volatility')
        ax2.set_title('Return Volatility by Component')
        ax2.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom', fontsize=8)

        # Plot 3: Occupancy by Component
        ax3 = axes[0, 2]
        bars = ax3.bar(df['component'], df['occupancy'], color=self.colors['tertiary'], alpha=0.7)
        ax3.set_xlabel('Component')
        ax3.set_ylabel('Occupancy')
        ax3.set_title('Occupancy by Component')
        ax3.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=8)

        # Plot 4: Mixing Weights
        ax4 = axes[1, 0]
        bars = ax4.bar(df['component'], df['mixing_weight'], color=self.colors['quaternary'], alpha=0.7)
        ax4.set_xlabel('Component')
        ax4.set_ylabel('Mixing Weight')
        ax4.set_title('Mixing Weights by Component')
        ax4.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=8)

        # Plot 5: Mean Range % by Component
        ax5 = axes[1, 1]
        bars = ax5.bar(df['component'], df['mean_range_pct'], color=self.colors['gray'], alpha=0.7)
        ax5.set_xlabel('Component')
        ax5.set_ylabel('Mean Range %')
        ax5.set_title('Mean Range % by Component')
        ax5.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom', fontsize=8)

        # Plot 6: Mean Rolling Vol by Component
        ax6 = axes[1, 2]
        bars = ax6.bar(df['component'], df['mean_rolling_vol'], color=self.colors['primary'], alpha=0.7)
        ax6.set_xlabel('Component')
        ax6.set_ylabel('Mean Rolling Vol')
        ax6.set_title('Mean Rolling Vol by Component')
        ax6.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()

        output_file = self.reporting_dir / "gmm_component_characteristics.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved GMM component characteristics to {output_file}")
        return output_file

    def generate_persistence_analysis(self, results: Dict) -> Optional[Path]:
        """Generate empirical persistence analysis."""
        if 'persistence' not in results or not results['persistence']:
            print("⚠️ Persistence data not found")
            return None

        persistence = results['persistence']
        splits = list(persistence.keys())

        if not splits:
            return None

        # Create figure
        fig, axes = plt.subplots(1, len(splits), figsize=(6*len(splits), 5))
        if len(splits) == 1:
            axes = [axes]

        fig.suptitle('GMM Empirical Persistence by Split', fontsize=14, fontweight='bold')

        for idx, split in enumerate(splits):
            ax = axes[idx]
            df = persistence[split]

            # Plot mean duration by component
            components = df.index
            mean_durations = df['mean_duration']

            bars = ax.bar(components, mean_durations, color=self.colors['primary'], alpha=0.7)
            ax.set_xlabel('Component')
            ax.set_ylabel('Mean Duration')
            ax.set_title(f'{split.capitalize()} Split')
            ax.grid(axis='y', alpha=0.3)

            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()

        output_file = self.reporting_dir / "gmm_empirical_persistence.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved GMM empirical persistence to {output_file}")
        return output_file

    def generate_empirical_transitions(self, results: Dict) -> Optional[Path]:
        """Generate empirical transition frequency heatmaps."""
        if 'transitions' not in results or not results['transitions']:
            print("⚠️ Transition data not found")
            return None

        transitions = results['transitions']
        splits = list(transitions.keys())

        if not splits:
            return None

        # Create figure
        fig, axes = plt.subplots(1, len(splits), figsize=(6*len(splits), 5))
        if len(splits) == 1:
            axes = [axes]

        fig.suptitle('GMM Empirical Transition Frequencies', fontsize=14, fontweight='bold')

        for idx, split in enumerate(splits):
            ax = axes[idx]
            df = transitions[split]

            # Create heatmap
            im = ax.imshow(df.values, cmap='Blues', aspect='auto', vmin=0, vmax=1)

            # Set ticks
            ax.set_xticks(np.arange(len(df.columns)))
            ax.set_yticks(np.arange(len(df.index)))
            ax.set_xticklabels(df.columns)
            ax.set_yticklabels(df.index)
            ax.set_xlabel('To Component')
            ax.set_ylabel('From Component')
            ax.set_title(f'{split.capitalize()} Split')

            # Add colorbar
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label('Frequency')

            # Add text annotations
            for i in range(len(df.index)):
                for j in range(len(df.columns)):
                    text = ax.text(j, i, f'{df.iloc[i, j]:.3f}',
                                  ha="center", va="center", color="black" if df.iloc[i, j] < 0.5 else "white", fontsize=8)

        plt.tight_layout()

        output_file = self.reporting_dir / "gmm_empirical_transitions.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved GMM empirical transitions to {output_file}")
        return output_file

    def generate_forecasting_performance(self, results: Dict) -> Optional[Path]:
        """Generate forecasting performance visualization (supplementary)."""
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
        ax1.set_title('GMM Forecasting Errors by Asset (Supplementary)')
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
        ax2.set_title('GMM Directional Accuracy by Asset (Supplementary)')
        ax2.set_ylim(0, 1)
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=8)

        plt.tight_layout()

        output_file = self.reporting_dir / "gmm_forecasting_performance_supplementary.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved GMM forecasting performance (supplementary) to {output_file}")
        return output_file

    def generate_trading_performance(self, results: Dict) -> Optional[Path]:
        """Generate trading performance visualization."""
        # Load trading results
        trading_file = self.output_dir / "trading" / "gmm_trading_performance_summary.csv"
        if not trading_file.exists():
            print("⚠️ GMM trading results not found")
            return None

        trading_df = pd.read_csv(trading_file)

        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Plot 1: Strategy vs Buy & Hold Returns
        x = np.arange(len(trading_df))
        width = 0.35

        bars1 = ax1.bar(x - width/2, trading_df['strategy_total_return_pct'], width,
                       label='GMM Strategy', color=self.colors['primary'], alpha=0.8)
        bars2 = ax1.bar(x + width/2, trading_df['buy_hold_total_return_pct'], width,
                       label='Buy & Hold', color=self.colors['secondary'], alpha=0.8)

        ax1.set_xlabel('Asset')
        ax1.set_ylabel('Return (%)')
        ax1.set_title('GMM Trading Performance by Asset')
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
        ax2.set_title('GMM Trading Metrics by Asset')
        ax2.set_xticks(x)
        ax2.set_xticklabels(trading_df['asset'])
        ax2.legend()
        ax2.grid(axis='y', alpha=0.3)

        plt.tight_layout()

        output_file = self.reporting_dir / "gmm_trading_performance.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved GMM trading performance to {output_file}")
        return output_file

    def generate_model_comparison(self, results: Dict) -> Optional[Path]:
        """Generate comparison with HMM models."""
        # Load HMM results if available
        hmm_baseline_dir = Path("reports/hmm_experiment_hourly_baseline")
        hmm_optimized_dir = Path("reports/hmm_experiment_hourly")

        hmm_data = {}

        # Load baseline HMM forecasts
        if hmm_baseline_dir.exists():
            forecast_dir = hmm_baseline_dir / "forecasts"
            for asset in ["BTC-USD", "ETH-USD", "LTC-USD"]:
                forecast_file = forecast_dir / f"{asset}_test_forecasts.csv"
                if forecast_file.exists():
                    hmm_data[f'baseline_{asset}'] = pd.read_csv(forecast_file)

        # Load optimized HMM forecasts
        if hmm_optimized_dir.exists():
            forecast_dir = hmm_optimized_dir / "forecasts"
            for asset in ["BTC-USD", "ETH-USD", "LTC-USD"]:
                forecast_file = forecast_dir / f"{asset}_test_forecasts.csv"
                if forecast_file.exists():
                    hmm_data[f'optimized_{asset}'] = pd.read_csv(forecast_file)

        # Load GMM forecasts
        gmm_data = results.get('forecasts', {})

        if not hmm_data or not gmm_data:
            print("⚠️ Insufficient data for model comparison")
            return None

        # Calculate metrics for all models
        comparison_data = []
        assets = ["BTC-USD", "ETH-USD", "LTC-USD"]

        for asset in assets:
            # GMM
            if asset in gmm_data:
                df = gmm_data[asset]
                predictions = df['predicted_return'].to_numpy()
                actuals = df['actual_return'].to_numpy()
                rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
                mae = np.mean(np.abs(actuals - predictions))
                pred_sign = np.sign(predictions)
                actual_sign = np.sign(actuals)
                directional_acc = np.mean(pred_sign == actual_sign)
                comparison_data.append({
                    'asset': asset,
                    'model': 'GMM',
                    'rmse': rmse,
                    'mae': mae,
                    'directional_accuracy': directional_acc
                })

            # Baseline HMM
            key = f'baseline_{asset}'
            if key in hmm_data:
                df = hmm_data[key]
                predictions = df['predicted_return'].to_numpy()
                actuals = df['actual_return'].to_numpy()
                rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
                mae = np.mean(np.abs(actuals - predictions))
                pred_sign = np.sign(predictions)
                actual_sign = np.sign(actuals)
                directional_acc = np.mean(pred_sign == actual_sign)
                comparison_data.append({
                    'asset': asset,
                    'model': 'Fixed HMM',
                    'rmse': rmse,
                    'mae': mae,
                    'directional_accuracy': directional_acc
                })

            # Optimized HMM
            key = f'optimized_{asset}'
            if key in hmm_data:
                df = hmm_data[key]
                predictions = df['predicted_return'].to_numpy()
                actuals = df['actual_return'].to_numpy()
                rmse = np.sqrt(np.mean((actuals - predictions) ** 2))
                mae = np.mean(np.abs(actuals - predictions))
                pred_sign = np.sign(predictions)
                actual_sign = np.sign(actuals)
                directional_acc = np.mean(pred_sign == actual_sign)
                comparison_data.append({
                    'asset': asset,
                    'model': 'Optimized HMM',
                    'rmse': rmse,
                    'mae': mae,
                    'directional_accuracy': directional_acc
                })

        comparison_df = pd.DataFrame(comparison_data)

        # Create figure
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle('Model Comparison: GMM vs HMM', fontsize=14, fontweight='bold')

        models = ['GMM', 'Fixed HMM', 'Optimized HMM']
        model_colors = {
            'GMM': self.colors['primary'],
            'Fixed HMM': self.colors['secondary'],
            'Optimized HMM': self.colors['tertiary']
        }

        # Plot 1: RMSE by Asset and Model
        ax1 = axes[0]
        for model in models:
            model_data = comparison_df[comparison_df['model'] == model]
            ax1.plot(model_data['asset'], model_data['rmse'], 'o-', label=model,
                    color=model_colors[model], linewidth=2, markersize=8)

        ax1.set_xlabel('Asset')
        ax1.set_ylabel('RMSE')
        ax1.set_title('RMSE by Asset and Model')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Plot 2: MAE by Asset and Model
        ax2 = axes[1]
        for model in models:
            model_data = comparison_df[comparison_df['model'] == model]
            ax2.plot(model_data['asset'], model_data['mae'], 'o-', label=model,
                    color=model_colors[model], linewidth=2, markersize=8)

        ax2.set_xlabel('Asset')
        ax2.set_ylabel('MAE')
        ax2.set_title('MAE by Asset and Model')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # Plot 3: Directional Accuracy by Asset and Model
        ax3 = axes[2]
        for model in models:
            model_data = comparison_df[comparison_df['model'] == model]
            ax3.plot(model_data['asset'], model_data['directional_accuracy'], 'o-', label=model,
                    color=model_colors[model], linewidth=2, markersize=8)

        ax3.set_xlabel('Asset')
        ax3.set_ylabel('Directional Accuracy')
        ax3.set_title('Directional Accuracy by Asset and Model')
        ax3.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random Guess')
        ax3.set_ylim(0, 1)
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        plt.tight_layout()

        output_file = self.reporting_dir / "model_comparison_gmm_vs_hmm.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Saved model comparison to {output_file}")
        return output_file

    def generate_cluster_scatter(self, results: Dict) -> Optional[Path]:
        """Generate the classic GMM scatter plot: observations colored by component.

        Uses the pooled test-set observations (features + hard component
        assignments) stored in the trading backtest output. Each panel shows
        one pair of features with per-component mean markers and 2-sigma
        covariance ellipses.
        """
        trading_file = self.output_dir / "trading" / "gmm_all_assets_trading_backtest.csv"
        if not trading_file.exists():
            print("⚠️ GMM trading backtest data not found")
            return None

        df = pd.read_csv(trading_file)
        required = {"log_return", "range_pct", "vol_change", "rolling_vol", "component"}
        if not required.issubset(df.columns):
            print("⚠️ Trading backtest CSV missing required columns")
            return None

        # Occupancy per component for legend labels
        counts = df["component"].value_counts().sort_index()
        total = len(df)
        palette = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                   '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
        comp_colors = {c: palette[i % len(palette)]
                       for i, c in enumerate(sorted(counts.index))}

        feature_pairs = [
            ("log_return", "rolling_vol", "Log Return", "Rolling Volatility (24h)"),
            ("log_return", "range_pct", "Log Return", "Intraday Range (%)"),
            ("range_pct", "vol_change", "Intraday Range (%)", "Volume Change"),
        ]

        fig, axes = plt.subplots(1, len(feature_pairs), figsize=(6 * len(feature_pairs), 5))
        fig.suptitle(
            "GMM Component Assignments — Test Split (last 20%% of sample), "
            "pooled BTC-USD + ETH-USD + LTC-USD, n=%d" % total,
            fontsize=14, fontweight="bold")

        for ax, (x_col, y_col, x_label, y_label) in zip(axes, feature_pairs):
            x_all = df[x_col].to_numpy()
            y_all = df[y_col].to_numpy()

            # Clip extreme tails for visibility (crypto returns are heavy-tailed)
            x_lo, x_hi = np.percentile(x_all, [0.5, 99.5])
            y_lo, y_hi = np.percentile(y_all, [0.5, 99.5])
            mask = (x_all >= x_lo) & (x_all <= x_hi) & (y_all >= y_lo) & (y_all <= y_hi)

            for comp in sorted(counts.index):
                m = mask & (df["component"].to_numpy() == comp)
                ax.scatter(x_all[m], y_all[m], s=4, alpha=0.35,
                           c=comp_colors[comp], label=f"Component {comp} ({counts[comp]/total:.1%})",
                           rasterized=True)

                # Component mean (ellipse center; no marker plotted)
                mx, my = np.mean(x_all[m]), np.mean(y_all[m])

                # 2-sigma covariance ellipse from empirical component covariance
                pts = np.column_stack([x_all[m], y_all[m]])
                if len(pts) > 10:
                    cov = np.cov(pts.T)
                    eigvals, eigvecs = np.linalg.eigh(cov)
                    order = np.argsort(eigvals)[::-1]
                    eigvals, eigvecs = eigvals[order], eigvecs[:, order]
                    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))
                    width, height = 4 * np.sqrt(eigvals[0]), 4 * np.sqrt(eigvals[1])
                    ellipse = mpatches.Ellipse(
                        (mx, my), width, height, angle=angle,
                        fill=False, edgecolor=comp_colors[comp],
                        linewidth=1.8, linestyle="--", alpha=0.9, zorder=4)
                    ax.add_patch(ellipse)

            ax.set_xlabel(x_label)
            ax.set_ylabel(y_label)
            ax.set_xlim(x_lo, x_hi)
            ax.set_ylim(y_lo, y_hi)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=8, loc="upper right")

        plt.tight_layout()

        output_file = self.reporting_dir / "gmm_cluster_scatter.png"
        plt.savefig(output_file, dpi=300, bbox_inches="tight")
        plt.close()

        print(f"✅ Saved GMM cluster scatter to {output_file}")
        return output_file

    def generate_all_visualizations(self) -> List[Path]:
        """Generate all visualizations."""
        results = self.load_results()
        output_files = []

        # Generate each visualization
        file1 = self.generate_model_selection_heatmap(results)
        if file1:
            output_files.append(file1)

        file2 = self.generate_component_characteristics(results)
        if file2:
            output_files.append(file2)

        file3 = self.generate_persistence_analysis(results)
        if file3:
            output_files.append(file3)

        file4 = self.generate_empirical_transitions(results)
        if file4:
            output_files.append(file4)

        file5 = self.generate_forecasting_performance(results)
        if file5:
            output_files.append(file5)

        file6 = self.generate_trading_performance(results)
        if file6:
            output_files.append(file6)

        file7 = self.generate_model_comparison(results)
        if file7:
            output_files.append(file7)

        file8 = self.generate_cluster_scatter(results)
        if file8:
            output_files.append(file8)

        return output_files


def main():
    """Main function to generate GMM visualizations."""
    visualizer = GMMVisualizer()
    output_files = visualizer.generate_all_visualizations()

    print(f"\n{'=' * 80}")
    print("GMM VISUALIZATIONS COMPLETE")
    print(f"{'=' * 80}")
    print(f"Generated {len(output_files)} visualizations:")
    for file in output_files:
        print(f"  - {file}")


if __name__ == "__main__":
    main()
