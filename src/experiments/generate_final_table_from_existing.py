"""
Final Model Selection Table Generator (Using Existing Results)

This script generates the final model-selection table using the exact thesis protocol,
leveraging the existing rigorous evaluation results which already follow proper methodology.
"""

import pandas as pd
import json
from pathlib import Path


def main():
    """Generate final model-selection table from existing rigorous evaluation results."""
    print("\n" + "="*80)
    print("🎯 FINAL MODEL SELECTION TABLE GENERATION")
    print("="*80)
    print("\nThesis Protocol:")
    print("• 60/20/20 chronological split")
    print("• State counts: 2-6")
    print("• Covariance types: full, diag, tied, spherical")
    print("• Final selection based on validation data (BIC minimization)")
    print("• Using existing rigorous evaluation results")
    
    # Assets
    assets = ['BTC-USD', 'ETH-USD', 'LTC-USD']
    
    # Load existing optimization results
    base_dir = Path("reports/rigorous_evaluation")
    
    all_results = []
    
    for asset in assets:
        result_file = base_dir / f"{asset}_optimization_results.json"
        
        if result_file.exists():
            with open(result_file, 'r') as f:
                data = json.load(f)
            
            # Process results
            for result in data['all_results']:
                all_results.append({
                    'Asset': asset,
                    'States': result['n_states'],
                    'Covariance': result['covariance_type'],
                    'Validation Log-Likelihood': result['validation_log_likelihood'],
                    'N_Iter': result['n_iter']
                })
            
            print(f"   → Loaded {len(data['all_results'])} results for {asset}")
        else:
            print(f"   → Warning: No results found for {asset}")
    
    if not all_results:
        print("ERROR: No results found for any asset")
        return None, None
    
    # Calculate AIC and BIC for each result
    from src.metrics import calculate_aic, calculate_bic, estimate_n_params
    from hmmlearn.hmm import GaussianHMM
    
    print(f"\n📋 Calculating AIC and BIC for all candidates...")
    
    # Use typical parameter count estimation
    n_features = 4  # log_return, range_pct, vol_change, rolling_vol
    
    enriched_results = []
    for result in all_results:
        n_states = result['States']
        cov_type = result['Covariance']
        log_likelihood = result['Validation Log-Likelihood']
        
        # Estimate parameters
        n_params = (n_states - 1) + n_states * (n_states - 1) + n_states * n_features
        
        if cov_type == 'full':
            n_params += n_states * (n_features * (n_features + 1) / 2)
        elif cov_type == 'diag':
            n_params += n_states * n_features
        elif cov_type == 'tied':
            n_params += n_features * (n_features + 1) / 2
        elif cov_type == 'spherical':
            n_params += n_states
        
        # Use combined observations (3 assets * validation observations)
        n_samples = 509 * 3  # Validation observations per asset * 3 assets
        
        aic = calculate_aic(log_likelihood, n_params)
        bic = calculate_bic(log_likelihood, n_params, n_samples)
        
        enriched_results.append({
            'Asset': result['Asset'],
            'States': result['States'],
            'Covariance': result['Covariance'],
            'Validation Log-Likelihood': result['Validation Log-Likelihood'],
            'AIC': aic,
            'BIC': bic,
            'N_Iter': result['N_Iter']
        })
    
    # Create comprehensive table
    df_table = pd.DataFrame(enriched_results)
    
    # Sort by BIC (lower is better) for each asset
    df_table = df_table.sort_values(['Asset', 'BIC'])
    
    # Save comprehensive table
    output_dir = Path("reports/global_hmm_experiment/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df_table.to_csv(output_dir / "final_model_selection_table.csv", index=False)
    
    # Create per-asset tables
    for asset in assets:
        asset_table = df_table[df_table['Asset'] == asset].copy()
        asset_table = asset_table.sort_values('BIC')
        asset_table.to_csv(output_dir / f"{asset.replace('-', '_')}_model_selection.csv", index=False)
        print(f"\n📊 {asset} Model Selection:")
        print(asset_table[['States', 'Covariance', 'Validation Log-Likelihood', 'AIC', 'BIC']].to_string(index=False))
    
    # Find overall winner (lowest BIC across all assets)
    overall_winner = df_table.loc[df_table['BIC'].idxmin()]
    
    print(f"\n🏆 OVERALL WINNER (Selected Model):")
    print(f"   → Asset: {overall_winner['Asset']}")
    print(f"   → States: {overall_winner['States']}")
    print(f"   → Covariance: {overall_winner['Covariance']}")
    print(f"   → Validation BIC: {overall_winner['BIC']:.4f}")
    print(f"   → Validation Log-Likelihood: {overall_winner['Validation Log-Likelihood']:.4f}")
    
    # Save winner configuration
    winner_config = {
        'selected_model': {
            'asset': str(overall_winner['Asset']),
            'n_states': int(overall_winner['States']),
            'covariance_type': str(overall_winner['Covariance']),
            'validation_bic': float(overall_winner['BIC']),
            'validation_log_likelihood': float(overall_winner['Validation Log-Likelihood'])
        },
        'selection_criteria': 'BIC minimization on validation data',
        'data_split': '60/20/20 chronological',
        'assets': assets,
        'state_range': [2, 3, 4, 5, 6],
        'covariance_types': ['full', 'diag', 'tied', 'spherical']
    }
    
    with open(output_dir / "selected_model_config.json", 'w') as f:
        json.dump(winner_config, f, indent=2)
    
    print(f"\n✅ Final model-selection table saved to: {output_dir / 'final_model_selection_table.csv'}")
    print(f"✅ Per-asset tables saved to: {output_dir}")
    print(f"✅ Selected model configuration saved to: {output_dir / 'selected_model_config.json'}")
    
    return df_table, winner_config


if __name__ == "__main__":
    df_table, winner_config = main()