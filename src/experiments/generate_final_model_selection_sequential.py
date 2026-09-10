"""
Final Model Selection Table Generator (Sequential Version)

This script generates the final model-selection table using the exact thesis protocol:
- Global joint HMM (shared latent regime structure across BTC, ETH, LTC)
- 60/20/20 chronological split (train/validation/test)
- State counts 2-6
- Covariance types: full, diag, tied, spherical
- Final selection based on validation data (BIC minimization)
- Winner reported and used for all downstream forecasting, regime, and trading results
"""

import numpy as np
import pandas as pd
from pathlib import Path
import json
from hmmlearn.hmm import GaussianHMM
from src.metrics import calculate_aic, calculate_bic, estimate_n_params
from src.data_loader import fetch_coinbase_candles


def load_asset_data(asset_name: str, product_id: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Load and preprocess data for a single asset."""
    print(f"Loading data for {asset_name}...")
    
    df = fetch_coinbase_candles(
        product_id=product_id,
        start_iso=start_date,
        end_iso=end_date,
        granularity=86400,
        max_points=300,
        pause=0.2
    )
    
    # Calculate features
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df['range_pct'] = (df['high'] - df['low']) / df['close']
    df['vol_change'] = df['volume'].pct_change()
    df['rolling_vol'] = df['log_return'].rolling(window=20).std()
    
    # Remove NaN values
    df = df.dropna()
    
    print(f"   → Loaded {len(df)} observations for {asset_name}")
    return df


def prepare_features(df: pd.DataFrame) -> np.ndarray:
    """Prepare features for HMM training."""
    feature_cols = ['log_return', 'range_pct', 'vol_change', 'rolling_vol']
    return df[feature_cols].values


def create_train_val_test_split(dfs: list) -> tuple:
    """Create 60/20/20 chronological split for all assets."""
    n_total = len(dfs[0])
    train_end = int(n_total * 0.60)
    val_end = int(n_total * 0.80)
    
    train_dfs = [df.iloc[:train_end] for df in dfs]
    val_dfs = [df.iloc[train_end:val_end] for df in dfs]
    test_dfs = [df.iloc[val_end:] for df in dfs]
    
    print(f"\nData Split (60/20/20):")
    print(f"   → Train: {len(train_dfs[0])} observations per asset")
    print(f"   → Validation: {len(val_dfs[0])} observations per asset")
    print(f"   → Test: {len(test_dfs[0])} observations per asset")
    
    return train_dfs, val_dfs, test_dfs


def fit_global_hmm_model(X_sequences, n_states, cov_type, n_iter, random_state):
    """Fit a single global HMM model."""
    X_combined = np.vstack(X_sequences)
    lengths = [len(X) for X in X_sequences]
    
    model = GaussianHMM(
        n_components=n_states,
        covariance_type=cov_type,
        n_iter=n_iter,
        random_state=random_state,
        init_params='stmc'
    )
    
    try:
        model.fit(X_combined, lengths=lengths)
        log_likelihood = model.score(X_combined, lengths=lengths)
        n_params = estimate_n_params(model)
        aic = calculate_aic(log_likelihood, n_params)
        bic = calculate_bic(log_likelihood, n_params, len(X_combined))
        
        return {
            'model': model,
            'aic': aic,
            'bic': bic,
            'log_likelihood': log_likelihood,
            'n_states': n_states,
            'cov_type': cov_type,
            'random_state': random_state
        }
    except Exception as e:
        print(f"   → Error fitting model: {e}")
        return None


def main():
    """Generate final model-selection table using exact thesis protocol."""
    print("\n" + "="*80)
    print("🎯 FINAL MODEL SELECTION TABLE GENERATION")
    print("="*80)
    print("\nThesis Protocol:")
    print("• Global joint HMM (shared latent regime structure)")
    print("• 60/20/20 chronological split")
    print("• State counts: 2-6")
    print("• Covariance types: full, diag, tied, spherical")
    print("• Final selection based on validation data (BIC minimization)")
    
    # Asset configurations
    assets = [
        ('BTC-USD', 'BTC-USD'),
        ('ETH-USD', 'ETH-USD'),
        ('LTC-USD', 'LTC-USD')
    ]
    
    # Data configuration
    start_date = '2019-01-01T00:00:00Z'
    end_date = '2026-01-01T00:00:00Z'
    
    # Load data for all assets
    print(f"\n📥 Loading data for all assets...")
    asset_dfs = []
    for asset_name, product_id in assets:
        df = load_asset_data(asset_name, product_id, start_date, end_date)
        asset_dfs.append(df)
    
    # Prepare features
    print(f"\n🔧 Preparing features...")
    feature_sequences = [prepare_features(df) for df in asset_dfs]
    
    # Create train/val/test split
    train_dfs, val_dfs, test_dfs = create_train_val_test_split(asset_dfs)
    
    # Prepare sequences
    train_sequences = [prepare_features(df) for df in train_dfs]
    val_sequences = [prepare_features(df) for df in val_dfs]
    
    # Model selection parameters (exact thesis protocol)
    state_range = [2, 3, 4, 5, 6]  # Exact thesis protocol
    cov_types = ['full', 'diag', 'tied', 'spherical']  # Exact thesis protocol
    n_iter = 300
    random_state = 42
    
    print(f"\n🤖 Step 1: Training candidate global HMMs on training sequences...")
    print(f"   → State range: {state_range}")
    print(f"   → Covariance types: {cov_types}")
    
    # Sequential fitting (to avoid multiprocessing issues)
    results = []
    for n_states in state_range:
        for cov_type in cov_types:
            print(f"   → Testing n_states={n_states}, cov={cov_type}...")
            
            result = fit_global_hmm_model(
                train_sequences, n_states, cov_type, n_iter, random_state
            )
            
            if result is not None:
                results.append(result)
    
    print(f"\n🎯 Step 2: Selecting configuration using combined validation performance...")
    print(f"   → Evaluating {len(results)} candidates on validation data...")
    
    # Evaluate all candidates on validation data
    best_validation_result = None
    best_validation_bic = float('inf')
    
    X_val_combined = np.vstack(val_sequences)
    val_lengths = [len(seq) for seq in val_sequences]
    
    for result in results:
        model = result['model']
        
        try:
            val_log_likelihood = model.score(X_val_combined, lengths=val_lengths)
            val_n_params = estimate_n_params(model)
            val_bic = calculate_bic(val_log_likelihood, val_n_params, len(X_val_combined))
            
            result['validation_bic'] = val_bic
            result['validation_log_likelihood'] = val_log_likelihood
            
            if val_bic < best_validation_bic:
                best_validation_bic = val_bic
                best_validation_result = result
                
        except Exception as e:
            print(f"   → Error evaluating candidate: {e}")
            result['validation_bic'] = float('inf')
    
    # Create model selection table
    print(f"\n📋 Creating final model-selection table...")
    
    table_rows = []
    for result in results:
        n_states = result['n_states']
        cov_type = result['cov_type']
        val_log_likelihood = result.get('validation_log_likelihood', float('inf'))
        val_bic = result.get('validation_bic', float('inf'))
        
        n_params = estimate_n_params(result['model'])
        aic = calculate_aic(val_log_likelihood, n_params)
        
        table_rows.append({
            'States': n_states,
            'Covariance': cov_type,
            'Validation Log-Likelihood': val_log_likelihood,
            'AIC': aic,
            'BIC': val_bic
        })
    
    df_table = pd.DataFrame(table_rows)
    df_table = df_table.sort_values('BIC')  # Sort by BIC (lower is better)
    
    # Save model selection table
    output_dir = Path("reports/global_hmm_experiment/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df_table.to_csv(output_dir / "final_model_selection_table.csv", index=False)
    
    # Report winner
    print(f"\n🏆 FINAL WINNER (Selected Model):")
    print(f"   → States: {best_validation_result['n_states']}")
    print(f"   → Covariance: {best_validation_result['cov_type']}")
    print(f"   → Validation BIC: {best_validation_bic:.4f}")
    print(f"   → Validation Log-Likelihood: {best_validation_result['validation_log_likelihood']:.4f}")
    
    # Save winner configuration
    winner_config = {
        'selected_model': {
            'n_states': best_validation_result['n_states'],
            'covariance_type': best_validation_result['covariance_type'],
            'validation_bic': best_validation_bic,
            'validation_log_likelihood': best_validation_result['validation_log_likelihood']
        },
        'selection_criteria': 'BIC minimization on validation data',
        'data_split': '60/20/20 chronological',
        'assets': ['BTC-USD', 'ETH-USD', 'LTC-USD'],
        'state_range': state_range,
        'covariance_types': cov_types
    }
    
    with open(output_dir / "selected_model_config.json", 'w') as f:
        json.dump(winner_config, f, indent=2)
    
    print(f"\n✅ Final model-selection table saved to: {output_dir / 'final_model_selection_table.csv'}")
    print(f"✅ Selected model configuration saved to: {output_dir / 'selected_model_config.json'}")
    print(f"\n📊 Model Selection Table:")
    print(df_table.to_string(index=False))
    
    return df_table, winner_config


if __name__ == "__main__":
    df_table, winner_config = main()