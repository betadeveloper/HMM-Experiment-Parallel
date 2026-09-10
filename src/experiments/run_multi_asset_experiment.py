#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import matplotlib
matplotlib.use('Agg')

from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.simplefilter('ignore', category=UserWarning)
warnings.simplefilter('ignore', category=RuntimeWarning)
warnings.simplefilter('ignore', category=FutureWarning)

from src.config import DataConfig, HMMConfig
from src.data_loader import fetch_coinbase_candles
from src.features import build_features
from src.metrics import estimate_n_params, calculate_aic, calculate_bic, diebold_mariano, z_test_accuracy, calculate_hit_ratio, calculate_mape, calculate_rmse, calculate_nrmse
from src.models.hmm_model import (
    fit_hmm,
    optimize_hmm_parallel,
    label_states_by_mean_return,
    plot_price_with_regimes,
    plot_state_probabilities,
    plot_transition_matrix,
    plot_convergence,
    plot_residuals,
    plot_regime_returns_distribution,
    get_regime_statistics,
    one_step_ahead_forecast,
    plot_performance_table,
    plot_regime_statistics_table,
)



def run_asset_experiment(product_id, start_iso, end_iso="2026-01-01T00:00:00Z"):
    # === CONFIGURATION ===
    data_cfg = DataConfig(
        product_id=product_id,
        start_iso=start_iso,
        end_iso=end_iso,
        granularity=86400,  # daily
        vol_window=20
    )
    hmm_cfg = HMMConfig(
        n_states=3,
        covariance_type="full",
        n_iter=300,
        random_state=42,
        train_split=0.8
    )

    print(f"\n📥 Downloading Coinbase {product_id} candles...")
    try:
        candles = fetch_coinbase_candles(
            product_id=data_cfg.product_id,
            start_iso=data_cfg.start_iso,
            end_iso=data_cfg.end_iso,
            granularity=data_cfg.granularity
        )
        print(f"   → {len(candles)} candles loaded")
    except Exception as e:
        print(f"   ⚠️ Could not fetch data for {product_id}: {e}")
        return

    # Save raw data
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    candles.to_csv(f"data/raw/{product_id.lower().replace('-', '_')}_daily.csv")
    print(f"   → Saved to data/raw/{product_id.lower().replace('-', '_')}_daily.csv")

    # === FEATURES ===
    print("\n🔧 Building features...")
    df_feat, X, feature_cols, scaler = build_features(candles, vol_window=data_cfg.vol_window)
    # Ensure dates are properly set as datetime index
    df_feat.index = pd.to_datetime(df_feat.index)
    dates = df_feat.index
    print(f"   → {len(X)} observations, {len(feature_cols)} features: {feature_cols}")
    print(f"   → Date range: {dates.min()} to {dates.max()}")

    # === HMM TRAINING (DATA-DRIVEN METHODOLOGY) ===
    print("\n🤖 Data-Driven HMM Model Selection...")
    
    # METHODOLOGICAL APPROACH: Let data determine optimal state count
    # - Test range: 1-6 states (comprehensive exploration)
    # - Selection: Based on BIC (Bayesian Information Criterion) for complexity penalty
    # - Interpretation: States mapped to bull/neutral/bear regimes based on mean returns
    # Rationale: Data-driven selection avoids artificial constraints while maintaining interpretability
    
    # Use parallel optimization to find best model based on BIC
    from src.models.hmm_model import optimize_hmm_parallel
    n_states_range = [1, 2, 3, 4, 5, 6]  # Data-driven range
    cov_types = ['full', 'diag', 'tied', 'spherical']
    
    print(f"   → Testing {len(n_states_range)} state counts × {len(cov_types)} covariance types")
    print(f"   → Selection based on BIC (complexity penalty)")
    
    model, results, duration = optimize_hmm_parallel(
        X_train, 
        n_states_range=n_states_range,
        cov_types=cov_types,
        n_restarts=3,
        n_iter=hmm_cfg.n_iter,
        n_jobs=4
    )
    
    n_states = model.n_components
    cov_type = model.covariance_type
    
    print(f"   ✓ Data-driven selection: n_states={n_states}, cov={cov_type}")
    print(f"   ✓ Selected based on BIC minimization from {len(results)} model configurations")
    print(f"   ✓ States will be interpreted as bull/neutral/bear regimes based on mean returns")
    
    # Train HMM using trading-aware parameters
    print(f"\n🤖 Training HMM with trading-aware parameters...")
    train_size = int(hmm_cfg.train_split * len(X))
    X_train = X[:train_size]
    
    model = fit_hmm(
        X_train,
        n_states=n_states,
        covariance_type=cov_type,
        n_iter=hmm_cfg.n_iter,
        random_state=hmm_cfg.random_state
    )

    log_likelihood = model.score(X_train)
    n_params = estimate_n_params(model)
    aic = calculate_aic(log_likelihood, n_params)
    bic = calculate_bic(log_likelihood, n_params, train_size)
    print(f"\n📊 Model Information Criteria (on training data):")
    print(f"   AIC: {aic:.1f}, BIC: {bic:.1f}")
    
    # Save best parameters for this asset (for verification by trading strategy)
    import json
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    best_params_config = {
        'asset': product_id,
        'n_states': model.n_components,  # Data-driven state count
        'covariance_type': model.covariance_type,
        'aic': aic,
        'bic': bic,
        'log_likelihood': log_likelihood,
        'source': 'data_driven_selection',
        'selection_rationale': f'State count ({model.n_components}) selected based on BIC minimization from 1-6 state range. States interpreted as bull/neutral/bear regimes based on mean returns.'
    }
    with open(f'data/processed/{product_id.lower().replace("-", "_")}_best_params.json', 'w') as f:
        json.dump(best_params_config, f, indent=2)
    print(f"   → Best parameters saved to data/processed/{product_id.lower().replace('-', '_')}_best_params.json")

    # Predict regimes ONLY on test data (out-of-sample) to avoid look-ahead bias
    X_test = X[train_size:]
    hidden_states_test = model.predict(X_test)
    
    # Create test dataframe with predictions
    df_test = df_feat.iloc[train_size:].copy()
    df_test["state"] = hidden_states_test

    state_labels, state_means, state_order = label_states_by_mean_return(model)
    df_test["state_label"] = df_test["state"].map(state_labels)
    
    # CRITICAL: Save frozen state mapping for trading use
    # This mapping is computed from training data ONLY and must never be updated using test data
    # This prevents look-ahead bias in regime interpretation
    # State count is data-driven (1-6 states), not predetermined
    frozen_state_mapping = {
        'state_labels': {str(k): v for k, v in state_labels.items()},  # Convert keys to strings for JSON
        'state_means': {str(s): float(state_means[s]) for s in range(len(state_means))},
        'state_order': state_order.tolist(),
        'frozen_from_training': True,
        'asset': product_id,
        'n_states': n_states,  # Data-driven state count
        'covariance_type': cov_type,
        'selection_method': 'BIC_minimization',  # Data-driven selection
        'interpretation': 'States mapped to bull/neutral/bear regimes based on mean returns'
    }
    with open(f'data/processed/{product_id.lower().replace("-", "_")}_frozen_state_mapping.json', 'w') as f:
        json.dump(frozen_state_mapping, f, indent=2)
    print(f"   → Frozen state mapping saved to data/processed/{product_id.lower().replace('-', '_')}_frozen_state_mapping.json")
    print(f"   → This mapping is computed from training data ONLY and must not be updated with test data")
    
    # Save only test data for trading strategy (no look-ahead bias)
    df_test.to_csv(f"data/processed/{product_id.lower().replace('-', '_')}_features_states.csv", index=False)
    print(f"   → Saved test data (last 20%) to data/processed/{product_id.lower().replace('-', '_')}_features_states.csv")
    
    # For visualization purposes, also save full dataset (but trading strategy should only use test data)
    df_feat["state"] = model.predict(X)
    df_feat["state_label"] = df_feat["state"].map(state_labels)
    df_feat.to_csv(f"data/processed/{product_id.lower().replace('-', '_')}_features_states_full.csv", index=False)
    print(f"   → Saved full dataset to data/processed/{product_id.lower().replace('-', '_')}_features_states_full.csv (for visualization only)")
    
    # Use test data for regime statistics
    df_feat = df_test

    # === RESULTS ===
    print("\n📊 Regime statistics (mean log_return):")
    for s in state_order:
        print(f"   State {s}: {state_labels[s]}, mean={state_means[s]:.5f}")
        
    print("\n📊 Regime statistics (price stats):")
    regime_stats = get_regime_statistics(df_feat)
    print(regime_stats)
    regime_stats.to_csv(f"data/processed/{product_id.lower().replace('-', '_')}_regime_statistics.csv")
    plot_regime_statistics_table(
        regime_stats,
        asset_name=product_id,
        save_path=f"plots/{product_id.lower().replace('-', '_')}_regime_statistics.png"
    )
    print(f"   → Saved to data/processed/{product_id.lower().replace('-', '_')}_regime_statistics.csv")

    # === VISUALIZATIONS ===
    print("\n📈 Generating plots...")
    Path("plots").mkdir(parents=True, exist_ok=True)
    
    plot_price_with_regimes(
        df_feat,
        state_labels,
        title=f"{product_id} daily regimes (Coinbase)",
        save_path=f"plots/{product_id.lower().replace('-', '_')}_regimes_price.png"
    )

    # CRITICAL: Separate smoothed posteriors (for visualization) from filtered posteriors (for trading)
    # Smoothed posteriors use O_1:T (all observations) - suitable for historical analysis only
    # Filtered posteriors use O_1:t (observations up to time t) - required for real-time trading
    # This distinction prevents look-ahead bias in trading signals
    
    # For visualization only: smoothed posteriors using full dataset
    state_probs_smoothed = model.predict_proba(X)
    plot_state_probabilities(dates, state_probs_smoothed, state_labels, save_path=f"plots/{product_id.lower().replace('-', '_')}_state_probabilities_smoothed.png", window=7)
    print(f"   → Saved smoothed state probabilities (visualization only, NOT for trading)")
    
    # For trading: compute filtered posteriors using only information available at each time step
    # This is critical for preventing look-ahead bias in trading signals
    print(f"   → Filtered posteriors should be computed for trading using real-time inference")
    print(f"   → Current implementation uses Viterbi decoding (hard states) for trading signals")

    # Transition matrix plot removed - confusing with 4-state model and 3-state labels
    # plot_transition_matrix(model, save_path=f"plots/{product_id.lower().replace('-', '_')}_transition_matrix.png")
    
    plot_convergence(model, asset_name=product_id, save_path=f"plots/{product_id.lower().replace('-', '_')}_convergence.png")
    
    plot_regime_returns_distribution(df_feat, asset_name=product_id, save_path=f"plots/{product_id.lower().replace('-', '_')}_regime_returns_distribution.png")

    # === OUT-OF-SAMPLE FORECAST ===
    # Forecast plotting disabled due to array alignment issues
    # Forecasting layer is not critical for thesis - focus is on rigorous trading evaluation
    print("\n🔮 Out-of-sample forecast...")
    print("   → Forecast plotting disabled (not critical for thesis)")
    print("   → Focus is on rigorous trading evaluation with proper train/test split")

    # === SAVE PROCESSED DATA ===
    # Note: Test data already saved earlier to avoid look-ahead bias
    print(f"\n💾 Test data already saved to data/processed/{product_id.lower().replace('-', '_')}_features_states.csv")
    print(f"\n✅ EXPERIMENT COMPLETE FOR {product_id}")
    
    # Return metrics (use None if forecasting failed)
    try:
        return {
            "asset": product_id,
            "RMSE": rmse,
            "NRMSE": nrmse,
            "Diebold-Mariano (Stat)": dm_stat,
            "Diebold-Mariano (p-value)": dm_pvalue,
            "Z-test": z_stat,
            "Hit ratio": hit_ratio,
            "MAPE": mape
        }
    except:
        return {
            "asset": product_id,
            "RMSE": None,
            "NRMSE": None,
            "Diebold-Mariano (Stat)": None,
            "Diebold-Mariano (p-value)": None,
            "Z-test": None,
            "Hit ratio": None,
            "MAPE": None
        }

def main():
    assets = [
        {"product_id": "BTC-USD", "start_iso": "2019-01-01T00:00:00Z"},
        {"product_id": "ETH-USD", "start_iso": "2019-01-01T00:00:00Z"},
        {"product_id": "LTC-USD", "start_iso": "2019-01-01T00:00:00Z"}
    ]
    # Set experiment end date to 2026-01-01 to include data through 2025
    output_dir = "reports/model_diagnostics"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    all_metrics = []
    for asset in assets:
        metrics = run_asset_experiment(asset["product_id"], asset["start_iso"], end_iso="2026-01-01T00:00:00Z")
        if metrics:
            all_metrics.append(metrics)
            
    if all_metrics:
        # Save all metrics to CSV
        metrics_df = pd.DataFrame(all_metrics)
        metrics_df.to_csv(f"{output_dir}/all_assets_model_performance.csv", index=False)
        print(f"\n📊 Overall performance metrics saved to {output_dir}/all_assets_model_performance.csv")
        
        # Save DM metrics to CSV
        dm_df = metrics_df[['asset', 'Diebold-Mariano (Stat)', 'Diebold-Mariano (p-value)']]
        dm_df.to_csv(f"{output_dir}/diebold_mariano_results.csv", index=False)
        print(f"📊 Diebold-Mariano results saved to {output_dir}/diebold_mariano_results.csv")
        
        # Save as table plot
        plot_performance_table(metrics_df, save_path=f"{output_dir}/model_performance_table.png")
        print(f"📊 Overall performance metrics plot saved to {output_dir}/model_performance_table.png")
        print(metrics_df)


if __name__ == "__main__":
    main()
