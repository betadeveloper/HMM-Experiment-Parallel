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
    dates = df_feat.index
    print(f"   → {len(X)} observations, {len(feature_cols)} features: {feature_cols}")

    # === HMM TRAINING (OPTIMIZED) ===
    print("\n🤖 Optimizing HMM (Parallel Grid Search)...")
    train_size = int(hmm_cfg.train_split * len(X))
    X_train = X[:train_size]
    
    n_states_range = [2, 3, 4]
    cov_types = ['full', 'diag']
    
    model, all_results, duration = optimize_hmm_parallel(
        X_train, 
        n_states_range=n_states_range, 
        cov_types=cov_types, 
        n_restarts=3
    )

    log_likelihood = model.score(X_train)
    n_params = estimate_n_params(model)
    aic = calculate_aic(log_likelihood, n_params)
    bic = calculate_bic(log_likelihood, n_params, train_size)
    print(f"\n📊 Model Information Criteria (on training data):")
    print(f"   AIC: {aic:.1f}, BIC: {bic:.1f}")

    hidden_states = model.predict(X)
    df_feat["state"] = hidden_states

    state_labels, state_means, state_order = label_states_by_mean_return(model)
    df_feat["state_label"] = df_feat["state"].map(state_labels)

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

    state_probs = model.predict_proba(X)
    plot_state_probabilities(dates, state_probs, state_labels, save_path=f"plots/{product_id.lower().replace('-', '_')}_state_probabilities.png", window=7)

    plot_transition_matrix(model, save_path=f"plots/{product_id.lower().replace('-', '_')}_transition_matrix.png")
    
    plot_convergence(model, asset_name=product_id, save_path=f"plots/{product_id.lower().replace('-', '_')}_convergence.png")
    
    plot_regime_returns_distribution(df_feat, asset_name=product_id, save_path=f"plots/{product_id.lower().replace('-', '_')}_regime_returns_distribution.png")

    # === FORECAST ===
    print("\n🔮 Out-of-sample forecast...")
    rmse, actual, forecast, prev_prices = one_step_ahead_forecast(
        model,
        X,
        df_feat["close"],
        train_size=train_size,
        plot=True,
        save_path=f"plots/{product_id.lower().replace('-', '_')}_forecast.png"
    )
    
    plot_residuals(actual, forecast, asset_name=product_id, save_path=f"plots/{product_id.lower().replace('-', '_')}_residuals.png")
    
    # prev_prices is now returned by one_step_ahead_forecast
    nrmse = calculate_nrmse(actual, forecast)
    dm_stat, dm_pvalue = diebold_mariano(actual, forecast, prev_prices)
    z_stat = z_test_accuracy(actual, forecast)
    hit_ratio = calculate_hit_ratio(actual, forecast)
    mape = calculate_mape(actual, forecast)
    
    print(f"   → RMSE: {rmse:.2f}")
    print(f"   → NRMSE: {nrmse:.4f}")
    print(f"   → Diebold-Mariano test (vs Random Walk): {dm_stat:.4f} (p={dm_pvalue:.4f})")
    print(f"   → Z-test for accuracy: {z_stat:.4f}")
    print(f"   → Hit ratio: {hit_ratio:.4f}")
    print(f"   → MAPE: {mape:.2f}%")
    
    # Regime-specific forecast performance
    test_states = hidden_states[train_size:]
    df_results = pd.DataFrame({'actual': actual, 'forecast': forecast, 'state': test_states})
    df_results['state_label'] = df_results['state'].map(state_labels)
    
    print("\n📊 Regime-specific RMSE:")
    regime_rmse = df_results.groupby('state_label').apply(
        lambda x: np.sqrt(np.mean((x['actual'] - x['forecast'])**2))
    )
    print(regime_rmse)
    regime_rmse.to_csv(f"data/processed/{product_id.lower().replace('-', '_')}_regime_specific_rmse.csv")
    print(f"   → Saved to data/processed/{product_id.lower().replace('-', '_')}_regime_specific_rmse.csv")

    # === SAVE PROCESSED DATA ===
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    df_feat.to_csv(f"data/processed/{product_id.lower().replace('-', '_')}_features_states.csv")
    print(f"\n💾 Processed data saved to data/processed/{product_id.lower().replace('-', '_')}_features_states.csv")
    print(f"\n✅ EXPERIMENT COMPLETE FOR {product_id}")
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
