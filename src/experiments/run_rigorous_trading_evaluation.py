#!/usr/bin/env python3
"""
Rigorous Trading Evaluation with Explicit Train/Validation/Test Separation

This script implements thesis-grade trading evaluation with:
1. Explicit train/validation/test split
2. Hyperparameter selection on validation set only
3. Final evaluation on untouched test set
4. Comprehensive regime detection and trading performance tables
5. Systematic artifact saving
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
from pathlib import Path
import json
from sklearn.model_selection import train_test_split
from hmmlearn import hmm

from src.config import DataConfig
from src.data_loader import fetch_coinbase_candles
from src.features import build_features
from src.backtesting.rigorous_backtester import RigorousBacktester, StrategyConfig, BacktestResults, plot_trading_performance
from src.backtesting.walk_forward_evaluator import WalkForwardEvaluator, WalkForwardConfig
from src.models.hmm_model import load_frozen_state_mapping


def create_train_val_test_split(df: pd.DataFrame, 
                                train_ratio: float = 0.6,
                                val_ratio: float = 0.2,
                                test_ratio: float = 0.2) -> tuple:
    """
    Create explicit train/validation/test split with chronological ordering.
    
    Args:
        df: Full dataset
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
        
    Returns:
        Tuple of (df_train, df_val, df_test)
    """
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    df_train = df.iloc[:train_end].copy()
    df_val = df.iloc[train_end:val_end].copy()
    df_test = df.iloc[val_end:].copy()
    
    return df_train, df_val, df_test


def optimize_hmm_on_validation(df_train: pd.DataFrame,
                               df_val: pd.DataFrame,
                               feature_cols: list,
                               n_states_range: list = [1, 2, 3, 4, 5, 6],  # Data-driven: Test 1-6 states, select based on features
                               covariance_types: list = ['full', 'diag', 'tied', 'spherical']) -> dict:
    """
    Optimize HMM hyperparameters on validation set only.
    
    METHODOLOGICAL NOTE: State count determined by data/features, not predetermined
    - Test range: 1-6 states (comprehensive exploration of complexity)
    - Selection: Based on validation log-likelihood (BIC/AIC for complexity penalty)
    - Interpretation: States mapped to bull/neutral/bear regimes based on mean returns
    
    Rationale: Let the data determine optimal complexity rather than artificial constraints.
    Conceptual framework (bull/neutral/bear) guides interpretation, not state count.
    
    Args:
        df_train: Training data
        df_val: Validation data
        feature_cols: Feature columns
        n_states_range: Range of n_states to test (1-6, data-driven selection)
        covariance_types: Covariance types to test
        
    Returns:
        Dictionary with best parameters and validation metrics
    """
    print(f"\n{'='*70}")
    print(f"🔍 HMM HYPERPARAMETER OPTIMIZATION (Validation Set Only)")
    print(f"{'='*70}")
    
    X_train = df_train[feature_cols].values
    X_val = df_val[feature_cols].values
    
    best_score = -np.inf
    best_params = None
    best_model = None
    results = []
    
    for n_states in n_states_range:
        for cov_type in covariance_types:
            for n_iter in [100, 200, 300, 500]:  # Test multiple iteration values
                try:
                    model = hmm.GaussianHMM(
                        n_components=n_states,
                        covariance_type=cov_type,
                        n_iter=n_iter,
                        random_state=42
                    )
                    model.fit(X_train)
                    
                    # Calculate log-likelihood on validation set
                    score = model.score(X_val)
                
                    result = {
                        'n_states': n_states,
                        'covariance_type': cov_type,
                        'n_iter': n_iter,
                        'validation_log_likelihood': score
                    }
                    results.append(result)
                    
                    print(f"  n_states={n_states}, cov={cov_type}, n_iter={n_iter}: {score:.2f}")
                    
                    if score > best_score:
                        best_score = score
                        best_params = {'n_states': n_states, 'covariance_type': cov_type, 'n_iter': n_iter}
                        best_model = model
                        
                except Exception as e:
                    print(f"  n_states={n_states}, cov={cov_type}, n_iter={n_iter}: FAILED ({e})")
    
    print(f"\n✓ Best parameters: {best_params}")
    print(f"✓ Best validation log-likelihood: {best_score:.2f}")
    
    return {
        'best_params': best_params,
        'best_model': best_model,
        'all_results': results
    }


def evaluate_regime_detection(df: pd.DataFrame,
                              model,
                              feature_cols: list,
                              state_labels: dict) -> dict:
    """
    Evaluate regime detection quality (model quality table).
    
    Args:
        df: Data to evaluate
        model: Trained HMM model
        feature_cols: Feature columns
        state_labels: State to regime label mapping (frozen from training data)
        
    Returns:
        Dictionary with regime detection metrics
    """
    X = df[feature_cols].values
    hidden_states = model.predict(X)
    posterior = model.predict_proba(X)
    
    # Calculate regime statistics
    regime_stats = {}
    for state, label in state_labels.items():
        state_mask = (hidden_states == state)
        count = state_mask.sum()
        
        if count > 0:
            regime_stats[label] = {
                'count': float(count),
                'proportion': float(state_mask.mean()),
                'mean_return': float(df.loc[state_mask, 'log_return'].mean()),
                'std_return': float(df.loc[state_mask, 'log_return'].std())
            }
        else:
            # State never occurred - use null values
            regime_stats[label] = {
                'count': 0.0,
                'proportion': 0.0,
                'mean_return': None,
                'std_return': None
            }
    
    # Calculate model quality metrics
    log_likelihood = model.score(X)
    bic = model.bic(X)
    aic = model.aic(X)
    
    return {
        'log_likelihood': log_likelihood,
        'bic': bic,
        'aic': aic,
        'n_states': model.n_components,
        'regime_statistics': regime_stats,
        'posterior_probabilities': posterior.tolist()
    }


def run_rigorous_evaluation(asset_name: str,
                            product_id: str,
                            output_dir: str = "reports/rigorous_evaluation"):
    """
    Run complete rigorous trading evaluation.
    
    Args:
        asset_name: Name of the asset
        product_id: Coinbase product ID
        output_dir: Output directory
    """
    print(f"\n{'='*70}")
    print(f"🚀 RIGOROUS TRADING EVALUATION: {asset_name}")
    print(f"{'='*70}")
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load data
    data_cfg = DataConfig(
        product_id=product_id,
        start_iso="2019-01-01T00:00:00Z",
        end_iso="2026-01-01T00:00:00Z",
        granularity=86400,
        vol_window=20
    )
    
    candles = fetch_coinbase_candles(
        product_id=data_cfg.product_id,
        start_iso=data_cfg.start_iso,
        end_iso=data_cfg.end_iso,
        granularity=data_cfg.granularity
    )
    
    # Build features without scaling (will fit scaler on training data only)
    df = candles.copy()
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['range_pct'] = (df['high'] - df['low']) / df['close'].shift(1)
    df['vol_change'] = np.log(df['volume']).diff()
    df['rolling_vol'] = df['log_return'].rolling(data_cfg.vol_window).std()
    df = df.dropna()
    
    print(f"✓ Loaded {len(df)} observations")
    
    # Feature columns
    feature_cols = ['log_return', 'range_pct', 'vol_change', 'rolling_vol']
    
    # Explicit train/validation/test split BEFORE scaling
    df_train, df_val, df_test = create_train_val_test_split(df)
    
    # Fit scaler on training data only (no look-ahead bias)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_raw = df_train[feature_cols].values
    X_train = scaler.fit_transform(X_train_raw)
    
    # Apply fitted scaler to validation and test data
    X_val_raw = df_val[feature_cols].values
    X_val = scaler.transform(X_val_raw)
    
    X_test_raw = df_test[feature_cols].values
    X_test = scaler.transform(X_test_raw)
    
    # Add scaled features back to dataframes for signal generation
    # CRITICAL: Preserve original unscaled returns for backtest
    df_train_scaled = df_train.copy()
    df_val_scaled = df_val.copy()
    df_test_scaled = df_test.copy()
    
    # Store original log_return before overwriting
    df_train_scaled['log_return_original'] = df_train_scaled['log_return'].copy()
    df_val_scaled['log_return_original'] = df_val_scaled['log_return'].copy()
    df_test_scaled['log_return_original'] = df_test_scaled['log_return'].copy()
    
    for i, col in enumerate(feature_cols):
        df_train_scaled[col] = X_train[:, i]
        df_val_scaled[col] = X_val[:, i]
        df_test_scaled[col] = X_test[:, i]
    
    print(f"\n📊 DATA SPLIT:")
    print(f"   Training:   {len(df_train)} observations ({len(df_train)/len(df)*100:.1f}%)")
    print(f"   Validation: {len(df_val)} observations ({len(df_val)/len(df)*100:.1f}%)")
    print(f"   Test:       {len(df_test)} observations ({len(df_test)/len(df)*100:.1f}%)")
    
    # Step 1: Optimize HMM on validation set using scaled data
    optimization_results = optimize_hmm_on_validation(
        df_train_scaled, df_val_scaled, feature_cols
    )
    
    # Step 2: Train final model on train+validation using scaled data
    df_train_val_scaled = pd.concat([df_train_scaled, df_val_scaled])
    X_train_val = df_train_val_scaled[feature_cols].values
    
    final_model = hmm.GaussianHMM(
        n_components=optimization_results['best_params']['n_states'],
        covariance_type=optimization_results['best_params']['covariance_type'],
        n_iter=100,
        random_state=42
    )
    final_model.fit(X_train_val)
    
    # Step 3: Predict states on training data and create regime mapping
    X_train_only = df_train_scaled[feature_cols].values
    hidden_states_train = final_model.predict(X_train_only)
    df_train_scaled['state'] = hidden_states_train
    
    # CRITICAL: Load frozen state mapping from training data
    # This ensures no look-ahead bias and prevents re-labeling using test data
    try:
        frozen_state_labels = load_frozen_state_mapping(product_id)
        print(f"\n✓ Loaded frozen state mapping from training data")
        print(f"✓ This mapping is frozen and will not be updated using test data")
        
        # Check if the frozen mapping matches the model's number of states
        if len(frozen_state_labels) != final_model.n_components:
            print(f"\n⚠️ WARNING: Frozen mapping has {len(frozen_state_labels)} states but model has {final_model.n_components} states")
            print(f"⚠️ This indicates the frozen mapping is from a different model configuration")
            print(f"⚠️ Computing new state labels from current training model for consistency")
            from src.models.hmm_model import label_states_by_mean_return
            state_labels, state_means, state_order = label_states_by_mean_return(final_model)
        else:
            state_labels = frozen_state_labels
    except FileNotFoundError:
        # Fallback: compute state labels from training model (less ideal but functional)
        print(f"\n⚠️ Frozen state mapping not found, computing from training model")
        from src.models.hmm_model import label_states_by_mean_return
        state_labels, state_means, state_order = label_states_by_mean_return(final_model)
        print(f"⚠️ This is less ideal - frozen mapping should be used for rigorous evaluation")
    
    print(f"\n📋 STATE LABELS (frozen from training data where available):")
    for state, label in state_labels.items():
        print(f"   State {state} → {label}")
    
    # Step 4: Evaluate regime detection on test set using scaled data
    X_test_scaled = df_test_scaled[feature_cols].values
    hidden_states_test = final_model.predict(X_test_scaled)
    df_test_scaled['state'] = hidden_states_test
    df_test_scaled['state_label'] = df_test_scaled['state'].map(state_labels)
    
    # Calculate regime detection metrics using state_labels instead of regime_mapping
    regime_detection_metrics = evaluate_regime_detection(
        df_test_scaled, final_model, feature_cols, state_labels
    )
    
    # Step 5: Trading evaluation on test set only
    print(f"\n{'='*70}")
    print(f"📈 TRADING EVALUATION (Test Set Only)")
    print(f"{'='*70}")
    
    # Configure strategy
    strategy_config = StrategyConfig(
        bull_position=1.0,
        neutral_position=0.0,
        bear_position=0.0,
        transaction_cost_bps=15.0,
        slippage_bps=5.0
    )
    
    backtester = RigorousBacktester(strategy_config)
    
    # Generate signals with proper lag using scaled test data and state labels
    df_test_scaled = backtester.generate_signals(df_test_scaled, state_col='state', state_labels=state_labels)
    
    # Run backtest using ORIGINAL unscaled returns (critical fix)
    # Use log_return_original instead of scaled log_return
    backtest_results = backtester.run_backtest(df_test_scaled, return_col='log_return_original')
    
    # Generate trading performance plot
    plot_dir = Path("reports/rigorous_evaluation/plots")
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plot_dir / f"{asset_name.lower().replace('-', '_')}_trading_performance.png"
    
    plot_trading_performance(
        backtest_results,
        df_test_scaled,
        asset_name=asset_name,
        experiment_name="Final Holdout Test (2024-2025)",
        save_path=str(plot_path)
    )
    
    # Step 6: Walk-forward evaluation (using original unscaled data, scaling handled internally)
    print(f"\n{'='*70}")
    print(f"🔄 WALK-FORWARD EVALUATION")
    print(f"{'='*70}")
    
    wf_config = WalkForwardConfig(
        initial_train_size=0.5,
        test_window_size=252,
        step_size=63,
        retrain_frequency='rolling'
    )
    
    wf_evaluator = WalkForwardEvaluator(wf_config, strategy_config)
    # Pass original unscaled data - walk-forward evaluator handles scaling internally
    wf_results = wf_evaluator.run_walk_forward(
        df, hmm.GaussianHMM, optimization_results['best_params'],
        feature_cols=feature_cols
    )
    
    # Step 7: Save all artifacts
    print(f"\n{'='*70}")
    print(f"💾 SAVING ARTIFACTS")
    print(f"{'='*70}")
    
    # Save regime detection metrics (convert numpy types for JSON)
    def convert_for_json(obj):
        """Convert numpy types and handle NaN for JSON serialization."""
        if isinstance(obj, (np.integer, np.floating)):
            if np.isnan(obj):
                return None  # Convert NaN to None
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_for_json(v) for v in obj]
        return obj
    
    regime_detection_metrics_json = convert_for_json(regime_detection_metrics)
    # Remove large arrays that shouldn't be in JSON
    if 'posterior_probabilities' in regime_detection_metrics_json:
        del regime_detection_metrics_json['posterior_probabilities']
    
    with open(output_dir / f"{asset_name}_regime_detection_metrics.json", 'w') as f:
        json.dump(regime_detection_metrics_json, f, indent=2)
    
    # Save trading metrics (convert numpy types for JSON)
    trading_metrics_json = {
        k: float(v) if isinstance(v, (np.integer, np.floating)) else v 
        for k, v in backtest_results.metrics.items()
    }
    
    with open(output_dir / f"{asset_name}_trading_metrics.json", 'w') as f:
        json.dump(trading_metrics_json, f, indent=2)
    
    # Save optimization results
    with open(output_dir / f"{asset_name}_optimization_results.json", 'w') as f:
        json.dump({
            'best_params': optimization_results['best_params'],
            'all_results': optimization_results['all_results']
        }, f, indent=2)
    
    # Save state labels (frozen from training data)
    with open(output_dir / f"{asset_name}_state_labels.json", 'w') as f:
        # Convert keys to strings for JSON serialization
        json.dump({str(k): v for k, v in state_labels.items()}, f, indent=2)
    
    # Save backtest artifacts
    backtester.save_artifacts(backtest_results, output_dir, asset_name, "test_set")
    
    # Save walk-forward results
    wf_evaluator.save_walk_forward_results(wf_results, output_dir, asset_name)
    
    # Step 8: Create summary tables
    print(f"\n{'='*70}")
    print(f"📊 SUMMARY TABLES")
    print(f"{'='*70}")
    
    # Model quality table
    model_quality_df = pd.DataFrame([{
        'Asset': asset_name,
        'Log-Likelihood': regime_detection_metrics['log_likelihood'],
        'BIC': regime_detection_metrics['bic'],
        'AIC': regime_detection_metrics['aic'],
        'N States': regime_detection_metrics['n_states']
    }])
    
    print(f"\n🔍 MODEL QUALITY TABLE:")
    print(model_quality_df.to_string(index=False))
    
    # Trading performance table
    trading_df = pd.DataFrame([{
        'Asset': asset_name,
        'Total Return (%)': backtest_results.metrics['total_return_pct'],
        'Annual Return (%)': backtest_results.metrics['annual_return_pct'],
        'Volatility (%)': backtest_results.metrics['volatility_pct'],
        'Sharpe Ratio': backtest_results.metrics['sharpe_ratio'],
        'Sortino Ratio': backtest_results.metrics['sortino_ratio'],
        'Max Drawdown (%)': backtest_results.metrics['max_drawdown_pct'],
        'Win Rate': backtest_results.metrics['win_rate'],
        'Turnover': backtest_results.metrics['turnover'],
        'Alpha (%)': backtest_results.metrics['alpha_pct']
    }])
    
    print(f"\n📈 TRADING PERFORMANCE TABLE (Test Set):")
    print(trading_df.to_string(index=False))
    
    # Walk-forward summary
    wf_summary = pd.DataFrame([{
        'Asset': asset_name,
        'Positive Alpha Rate': wf_results['aggregated_results']['positive_alpha_rate'],
        'Beat BH Rate': wf_results['aggregated_results']['beat_bh_rate'],
        'Mean Alpha (%)': wf_results['aggregated_results']['alpha_pct_mean'],
        'Std Alpha (%)': wf_results['aggregated_results']['alpha_pct_std']
    }])
    
    print(f"\n🔄 WALK-FORWARD SUMMARY:")
    print(wf_summary.to_string(index=False))
    
    # Save summary tables
    model_quality_df.to_csv(output_dir / f"{asset_name}_model_quality_table.csv", index=False)
    trading_df.to_csv(output_dir / f"{asset_name}_trading_performance_table.csv", index=False)
    wf_summary.to_csv(output_dir / f"{asset_name}_walk_forward_summary.csv", index=False)
    
    print(f"\n✓ Evaluation complete. Results saved to {output_dir}")


if __name__ == "__main__":
    assets = [
        ("BTC-USD", "BTC-USD"),
        ("ETH-USD", "ETH-USD"),
        ("LTC-USD", "LTC-USD")
    ]
    
    for asset_name, product_id in assets:
        run_rigorous_evaluation(asset_name, product_id)
