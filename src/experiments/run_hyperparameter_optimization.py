#!/usr/bin/env python3
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import time
import pandas as pd
import warnings
from pathlib import Path
warnings.simplefilter('ignore', category=UserWarning)
warnings.simplefilter('ignore', category=RuntimeWarning)
from src.config import DataConfig
from src.data_loader import fetch_coinbase_candles
from src.features import build_features
from src.experiments.hmm_optimizer import optimize_hmm_hyperparameters
from src.models.hmm_model import plot_performance_comparison, plot_scaling_performance, plot_execution_time_by_workers

def main():
    # === CONFIGURATION ===
    data_cfg = DataConfig(
        product_id="BTC-USD",
        start_iso="2019-01-01T00:00:00Z",
        end_iso="2026-01-01T00:00:00Z",
        granularity=86400,  # daily
        vol_window=20
    )

    # Load data (should already exist or fetch)
    print("📥 Loading data...")
    candles = fetch_coinbase_candles(
        product_id=data_cfg.product_id,
        start_iso=data_cfg.start_iso,
        end_iso=data_cfg.end_iso,
        granularity=data_cfg.granularity
    )

    # === FEATURES ===
    print("\n🔧 Building features...")
    df_feat, X, feature_cols, scaler = build_features(candles, vol_window=data_cfg.vol_window)
    
    # === HYPERPARAMETER GRID ===
    # Expanded comprehensive grid for thorough optimization
    # More states, iterations, and covariance types for better model selection
    param_grid = {
        'n_states': [1, 2, 3, 4, 5, 6],  # Data-driven: Testing 1-6 states, selection based on features
        'covariance_type': ['full', 'diag', 'tied', 'spherical'],
        'n_iter': [100, 200, 300, 500]
    }
    
    # Benchmarking
    print("\n⚙️ Benchmarking parallel performance...")
    
    worker_counts = [1, 2, 4, 8]
    times = []
    
    for n_jobs in worker_counts:
        print(f"   Running with {n_jobs} worker(s)...")
        start = time.time()
        _ = optimize_hmm_hyperparameters(X, df_feat["close"], param_grid, n_jobs=n_jobs)
        duration = time.time() - start
        times.append(duration)
        print(f"   Time: {duration:.2f} seconds.")
    
    speedups = [times[0] / t for t in times]
    
    # Save scaling plot
    plot_scaling_performance(worker_counts, speedups, save_path="plots/scaling_performance.png")
    plot_execution_time_by_workers(worker_counts, times, save_path="plots/execution_time_by_workers.png")
    
    # Final optimized run
    print("\n🚀 Running final optimized search...")
    results = optimize_hmm_hyperparameters(X, df_feat["close"], param_grid)
    
    # === RESULTS ===
    print("\n📊 Optimization Results:")
    for result in results:
        params = result['params']
        print(f"   {params} -> RMSE: {result['rmse']:.4f}, AIC: {result['aic']:.1f}, BIC: {result['bic']:.1f}")
    
    # Select best model based on minimum RMSE (most accurate forecasting)
    best_result = min(results, key=lambda x: x['rmse'])
    best_params = best_result['params']
    best_rmse = best_result['rmse']
    best_bic = best_result['bic']
    
    print(f"\n🏆 Best Parameters: {best_params} with RMSE: {best_rmse:.4f}, BIC: {best_bic:.1f}")
    
    # Save best parameters to file for use in other scripts
    import json
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    best_params_config = {
        'best_params': best_params,
        'best_bic': best_bic,
        'best_rmse': best_rmse,
        'selection_criterion': 'RMSE',
        'all_results': results
    }
    with open('data/processed/best_hmm_params.json', 'w') as f:
        json.dump(best_params_config, f, indent=2)
    print(f"   → Best parameters saved to data/processed/best_hmm_params.json")
    
    print("\n✅ OPTIMIZATION COMPLETE")

if __name__ == "__main__":
    main()
