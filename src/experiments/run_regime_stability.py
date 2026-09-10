#!/usr/bin/env python3
"""
Regime Stability Analysis
Analyzes regime duration, transition probabilities, and stability over time
Addresses the gap of no regime stability analysis
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import DataConfig, HMMConfig
from src.data_loader import fetch_coinbase_candles
from src.features import build_features
from src.models.hmm_model import fit_hmm, label_states_by_mean_return

def analyze_regime_stability(df_feat, model):
    """
    Analyze regime stability.
    
    Args:
        df_feat: DataFrame with features and state labels
        model: Fitted HMM model
    
    Returns:
        Dictionary with stability metrics
    """
    # Regime duration analysis
    df_feat['state'] = model.predict(df_feat[['log_return', 'range_pct', 'vol_change', 'rolling_vol']].values)
    
    # Calculate regime durations
    state_labels, state_means, state_order = label_states_by_mean_return(model)
    df_feat['state_label'] = df_feat['state'].map(state_labels)
    
    # Find regime transitions
    df_feat['regime_change'] = df_feat['state_label'].ne(df_feat['state_label'].shift()).cumsum()
    
    # Calculate duration for each regime
    regime_durations = df_feat.groupby(['regime_change', 'state_label']).size().reset_index(name='duration')
    
    # Average duration by regime type
    avg_duration_by_regime = regime_durations.groupby('state_label')['duration'].agg(['mean', 'std', 'min', 'max'])
    
    # Transition matrix
    transitions = df_feat['state'].values
    transition_counts = np.zeros((model.n_components, model.n_components))
    
    for i in range(len(transitions) - 1):
        from_state = transitions[i]
        to_state = transitions[i + 1]
        transition_counts[from_state, to_state] += 1
    
    # Normalize to get probabilities
    transition_matrix = transition_counts / transition_counts.sum(axis=1, keepdims=True)
    
    # Map to regime labels
    state_to_label = {i: state_labels[i] for i in range(model.n_components)}
    
    # Regime persistence (probability of staying in same regime)
    persistence = np.diag(transition_matrix)
    
    return {
        'avg_duration_by_regime': avg_duration_by_regime,
        'transition_matrix': transition_matrix,
        'state_to_label': state_to_label,
        'persistence': persistence,
        'regime_durations': regime_durations
    }

def test_regime_stability_for_asset(asset_name, product_id, n_states=None, cov_type='full'):  # Data-driven: n_states determined by BIC
    """
    Test regime stability for a single asset.
    
    METHODOLOGICAL NOTE: Data-driven state count selection
    - If n_states is None: Use BIC minimization to select optimal state count (1-6 range)
    - If n_states is specified: Use the specified state count
    - Interpretation: States mapped to bull/neutral/bear regimes based on mean returns
    
    Args:
        asset_name: Name of the asset
        product_id: Product ID for Coinbase API
        n_states: Number of HMM states (None for data-driven selection)
        cov_type: Covariance type
    
    Returns:
        Dictionary with stability results
    """
    print(f"\n{'='*70}")
    print(f"🔬 REGIME STABILITY ANALYSIS: {asset_name}")
    print(f"{'='*70}")
    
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
    
    df_feat, X, feature_cols, scaler = build_features(candles, vol_window=data_cfg.vol_window)
    
    # Train HMM (data-driven state selection if n_states is None)
    train_size = int(0.8 * len(X))
    X_train = X[:train_size]
    
    if n_states is None:
        # Data-driven selection: Use BIC minimization to find optimal state count
        from src.models.hmm_model import optimize_hmm_parallel
        print(f"   → Data-driven state count selection (1-6 range)")
        model, results, _ = optimize_hmm_parallel(
            X_train,
            n_states_range=[1, 2, 3, 4, 5, 6],
            cov_types=[cov_type],
            n_restarts=3,
            n_iter=300,
            n_jobs=4
        )
        n_states = model.n_components
        print(f"   → Selected n_states={n_states} based on BIC minimization")
    else:
        # Use specified state count
        model = fit_hmm(
            X_train,
            n_states=n_states,
            covariance_type=cov_type,
            n_iter=300,
            random_state=42
        )
    
    # Analyze stability
    stability_results = analyze_regime_stability(df_feat, model)
    
    # Print results
    print(f"\n📊 REGIME DURATION STATISTICS:")
    print(stability_results['avg_duration_by_regime'])
    
    print(f"\n📊 TRANSITION MATRIX:")
    transition_df = pd.DataFrame(
        stability_results['transition_matrix'],
        index=[stability_results['state_to_label'][i] for i in range(n_states)],
        columns=[stability_results['state_to_label'][i] for i in range(n_states)]
    )
    print(transition_df.round(3))
    
    print(f"\n📊 REGIME PERSISTENCE (probability of staying in same regime):")
    for i in range(n_states):
        label = stability_results['state_to_label'][i]
        persistence = stability_results['persistence'][i]
        print(f"   {label}: {persistence:.3f}")
    
    return {
        'asset': asset_name,
        'stability_results': stability_results,
        'transition_df': transition_df
    }

def plot_regime_stability(results, asset_name, output_dir):
    """Plot regime stability analysis."""
    stability_results = results['stability_results']
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'Regime Stability Analysis: {asset_name}', fontsize=16, fontweight='bold')
    
    # Regime duration boxplot
    regime_durations = stability_results['regime_durations']
    if not regime_durations.empty:
        sns.boxplot(data=regime_durations, x='state_label', y='duration', ax=axes[0, 0])
        axes[0, 0].set_xlabel('Regime Type', fontsize=12)
        axes[0, 0].set_ylabel('Duration (days)', fontsize=12)
        axes[0, 0].set_title('Regime Duration Distribution', fontsize=13, fontweight='bold')
        axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Transition matrix heatmap
    transition_df = results['transition_df']
    sns.heatmap(transition_df, annot=True, fmt='.3f', cmap='YlOrRd', ax=axes[0, 1], cbar_kws={'label': 'Probability'})
    axes[0, 1].set_xlabel('To Regime', fontsize=12)
    axes[0, 1].set_ylabel('From Regime', fontsize=12)
    axes[0, 1].set_title('Regime Transition Probabilities', fontsize=13, fontweight='bold')
    
    # Regime persistence
    persistence = stability_results['persistence']
    state_to_label = stability_results['state_to_label']
    labels = [state_to_label[i] for i in range(len(persistence))]
    colors = ['green' if p > 0.5 else 'orange' if p > 0.3 else 'red' for p in persistence]
    axes[1, 0].barh(labels, persistence, color=colors, alpha=0.7)
    axes[1, 0].axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='50% threshold')
    axes[1, 0].set_xlabel('Persistence Probability', fontsize=12)
    axes[1, 0].set_ylabel('Regime Type', fontsize=12)
    axes[1, 0].set_title('Regime Persistence', fontsize=13, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3, axis='x')
    
    # Average duration by regime
    avg_duration = stability_results['avg_duration_by_regime']
    axes[1, 1].bar(avg_duration.index, avg_duration['mean'], color='steelblue', alpha=0.7, yerr=avg_duration['std'], capsize=5)
    axes[1, 1].set_xlabel('Regime Type', fontsize=12)
    axes[1, 1].set_ylabel('Average Duration (days)', fontsize=12)
    axes[1, 1].set_title('Average Regime Duration', fontsize=13, fontweight='bold')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = f"{output_dir}/{asset_name.lower().replace('-', '_')}_regime_stability.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"   → Saved to {output_path}")
    plt.close()

def main():
    """Run regime stability analysis for all assets."""
    print("\n" + "="*70)
    print("🔬 REGIME STABILITY ANALYSIS")
    print("="*70)
    
    assets = [
        ('BTC-USD', 'BTC-USD'),
        ('ETH-USD', 'ETH-USD'),
        ('LTC-USD', 'LTC-USD')
    ]
    
    all_results = {}
    output_dir = "reports/regime_stability"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    for asset_name, product_id in assets:
        results = test_regime_stability_for_asset(asset_name, product_id, n_states=None, cov_type='full')  # Data-driven: BIC selection
        all_results[asset_name] = results
        plot_regime_stability(results, asset_name, output_dir)
    
    print("\n✅ REGIME STABILITY ANALYSIS COMPLETE")

if __name__ == "__main__":
    main()
