#!/usr/bin/env python3
"""
Walk-Forward Evaluation Module for Robust Out-of-Sample Testing

This module provides walk-forward (rolling/expanding window) validation
to strengthen the trading results beyond a single train/test split.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import json

from src.backtesting.rigorous_backtester import RigorousBacktester, StrategyConfig, BacktestResults
from src.models.hmm_model import optimize_hmm_parallel, label_states_by_mean_return


@dataclass
class WalkForwardConfig:
    """Configuration for walk-forward evaluation."""
    initial_train_size: float = 0.5      # Initial training window size (50%)
    test_window_size: int = 252         # Test window size in days (1 year)
    step_size: int = 63                 # Step size in days (3 months)
    retrain_frequency: str = 'rolling'  # 'rolling' or 'expanding'
    min_train_observations: int = 500   # Minimum observations for training


class WalkForwardEvaluator:
    """
    Walk-forward evaluation with rolling or expanding windows.
    
    This provides much stronger validation than a single split by:
    - Testing the strategy across multiple time periods
    - Adapting to changing market conditions
    - Providing more robust performance estimates
    """
    
    def __init__(self, config: WalkForwardConfig, strategy_config: StrategyConfig):
        """
        Initialize walk-forward evaluator.
        
        Args:
            config: WalkForwardConfig with window parameters
            strategy_config: StrategyConfig with trading parameters
        """
        self.wf_config = config
        self.strategy_config = strategy_config
        self.backtester = RigorousBacktester(strategy_config)
        
    def run_walk_forward(self,
                        df: pd.DataFrame,
                        hmm_model_class,
                        hmm_params: Dict,
                        state_col: str = 'state',
                        return_col: str = 'log_return',
                        feature_cols: List[str] = None) -> Dict:
        """
        Run walk-forward evaluation.
        
        Args:
            df: Full dataset with features and returns
            hmm_model_class: HMM model class (e.g., GaussianHMM)
            hmm_params: Dictionary of HMM hyperparameters
            state_col: Column name for state labels
            return_col: Column name for returns
            feature_cols: List of feature columns for HMM
            
        Returns:
            Dictionary with walk-forward results
        """
        df = df.copy()
        df = df.sort_index()
        
        if feature_cols is None:
            feature_cols = [col for col in df.columns if col not in [state_col, return_col, 'close']]
        
        total_observations = len(df)
        initial_train_size = int(self.wf_config.initial_train_size * total_observations)
        
        # Ensure minimum training size
        if initial_train_size < self.wf_config.min_train_observations:
            initial_train_size = self.wf_config.min_train_observations
        
        results = []
        current_train_end = initial_train_size
        
        print(f"\n{'='*70}")
        print(f"🔄 WALK-FORWARD EVALUATION")
        print(f"{'='*70}")
        print(f"Total observations: {total_observations}")
        print(f"Initial train size: {initial_train_size}")
        print(f"Test window size: {self.wf_config.test_window_size}")
        print(f"Step size: {self.wf_config.step_size}")
        print(f"Retrain frequency: {self.wf_config.retrain_frequency}")
        
        iteration = 0
        while current_train_end + self.wf_config.test_window_size < total_observations:
            iteration += 1
            print(f"\n--- Iteration {iteration} ---")
            
            # Define train and test windows
            train_start = 0 if self.wf_config.retrain_frequency == 'expanding' else current_train_end - initial_train_size
            train_end = current_train_end
            test_start = current_train_end
            test_end = min(current_train_end + self.wf_config.test_window_size, total_observations)
            
            print(f"Train window: {df.index[train_start]} to {df.index[train_end-1]} ({train_end - train_start} obs)")
            print(f"Test window: {df.index[test_start]} to {df.index[test_end-1]} ({test_end - test_start} obs)")
            
            # Split data
            df_train = df.iloc[train_start:train_end].copy()
            df_test = df.iloc[test_start:test_end].copy()
            
            # Fit scaler on training data only (no look-ahead bias)
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_train_raw = df_train[feature_cols].values
            X_train = scaler.fit_transform(X_train_raw)
            
            # Apply fitted scaler to test data
            X_test_raw = df_test[feature_cols].values
            X_test = scaler.transform(X_test_raw)
            
            # Convert parameter names for hmmlearn
            hmm_params_converted = hmm_params.copy()
            if 'n_states' in hmm_params_converted:
                hmm_params_converted['n_components'] = hmm_params_converted.pop('n_states')
            
            model = hmm_model_class(**hmm_params_converted)
            model.fit(X_train)
            
            # Get state labels from HMM model for proper signal generation
            from src.models.hmm_model import label_states_by_mean_return
            state_labels, state_means, state_order = label_states_by_mean_return(model)
            
            # Predict regimes on test data
            X_test = df_test[feature_cols].values
            hidden_states_test = model.predict(X_test)
            df_test['state'] = hidden_states_test
            df_test['state_label'] = df_test['state'].map(state_labels)
            
            # Generate signals with proper lag using state labels
            df_test = self.backtester.generate_signals(df_test, state_col='state', state_labels=state_labels)
            
            # Run backtest
            backtest_results = self.backtester.run_backtest(df_test, return_col)
            
            # Store results
            result = {
                'iteration': iteration,
                'train_start': df.index[train_start],
                'train_end': df.index[train_end-1],
                'test_start': df.index[test_start],
                'test_end': df.index[test_end-1],
                'train_size': train_end - train_start,
                'test_size': test_end - test_start,
                'metrics': backtest_results.metrics,
                'state_labels': state_labels  # Store state labels instead of regime_mapping
            }
            results.append(result)
            
            print(f"Strategy Return: {backtest_results.metrics['total_return_pct']:.2f}%")
            print(f"BH Return: {backtest_results.metrics['bh_total_return_pct']:.2f}%")
            print(f"Alpha: {backtest_results.metrics['alpha_pct']:.2f}%")
            
            # Move window forward
            current_train_end += self.wf_config.step_size
        
        # Aggregate results
        aggregated = self._aggregate_walk_forward_results(results)
        
        return {
            'individual_results': results,
            'aggregated_results': aggregated,
            'config': {
                'initial_train_size': self.wf_config.initial_train_size,
                'test_window_size': self.wf_config.test_window_size,
                'step_size': self.wf_config.step_size,
                'retrain_frequency': self.wf_config.retrain_frequency,
                'total_iterations': len(results)
            }
        }
    
    def _aggregate_walk_forward_results(self, results: List[Dict]) -> Dict:
        """
        Aggregate walk-forward results across all iterations.
        
        Args:
            results: List of individual iteration results
            
        Returns:
            Dictionary with aggregated metrics
        """
        # Extract metrics from each iteration
        metrics_list = [r['metrics'] for r in results]
        
        # Calculate statistics across iterations
        aggregated = {}
        
        for key in metrics_list[0].keys():
            values = [m[key] for m in metrics_list]
            aggregated[f'{key}_mean'] = np.mean(values)
            aggregated[f'{key}_std'] = np.std(values)
            aggregated[f'{key}_min'] = np.min(values)
            aggregated[f'{key}_max'] = np.max(values)
        
        # Success rate (iterations with positive alpha)
        positive_alpha_count = sum(1 for m in metrics_list if m['alpha_pct'] > 0)
        aggregated['positive_alpha_rate'] = positive_alpha_count / len(metrics_list)
        
        # Success rate (iterations beating BH)
        beat_bh_count = sum(1 for m in metrics_list if m['total_return_pct'] > m['bh_total_return_pct'])
        aggregated['beat_bh_rate'] = beat_bh_count / len(metrics_list)
        
        return aggregated
    
    def save_walk_forward_results(self, 
                                  results: Dict,
                                  output_dir: Path,
                                  asset_name: str):
        """
        Save walk-forward results systematically.
        
        Args:
            results: Walk-forward results dictionary
            output_dir: Directory to save results
            asset_name: Name of the asset
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save individual results
        individual_df = pd.DataFrame([{
            'iteration': r['iteration'],
            'train_start': r['train_start'],
            'train_end': r['train_end'],
            'test_start': r['test_start'],
            'test_end': r['test_end'],
            'train_size': r['train_size'],
            'test_size': r['test_size'],
            **r['metrics']
        } for r in results['individual_results']])
        
        individual_df.to_csv(output_dir / f"{asset_name}_walk_forward_individual.csv", index=False)
        
        # Helper function to convert numpy types for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj
        
        # Save aggregated results (convert numpy types for JSON serialization)
        aggregated_results_clean = convert_numpy_types(results['aggregated_results'])
        with open(output_dir / f"{asset_name}_walk_forward_aggregated.json", 'w') as f:
            json.dump(aggregated_results_clean, f, indent=2)
        
        # Save config
        config_clean = convert_numpy_types(results['config'])
        with open(output_dir / f"{asset_name}_walk_forward_config.json", 'w') as f:
            json.dump(config_clean, f, indent=2)
        
        print(f"\n✓ Saved walk-forward results to {output_dir}")
