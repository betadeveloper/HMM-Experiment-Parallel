"""
CPU Scaling Experiment for 1, 2, 4, 8 Workers

This script runs the HMM model selection with different worker counts
to measure runtime speedup and efficiency.
"""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import time
from joblib import Parallel, delayed
from hmmlearn.hmm import GaussianHMM
from src.data_loader import fetch_coinbase_candles
from src.metrics import calculate_aic, calculate_bic, estimate_n_params


def fit_hmm_worker(X, n_states, cov_type, random_state):
    """Worker function for parallel HMM fitting."""
    model = GaussianHMM(
        n_components=n_states,
        covariance_type=cov_type,
        n_iter=300,
        random_state=random_state
    )
    model.fit(X)
    log_likelihood = model.score(X)
    
    return {
        'n_states': n_states,
        'cov_type': cov_type,
        'random_state': random_state,
        'log_likelihood': log_likelihood,
        'converged': model.monitor_.converged
    }


def run_cpu_scaling_experiment():
    """Run CPU scaling experiment for 1, 2, 4, 8 workers."""
    
    print("\n" + "="*80)
    print("⚡ CPU SCALING EXPERIMENT")
    print("="*80)
    
    # Load BTC data for experiment
    print("\nLoading BTC-USD data...")
    df = fetch_coinbase_candles(
        product_id='BTC-USD',
        start_iso='2019-01-01T00:00:00Z',
        end_iso='2021-01-01T00:00:00Z',
        granularity=86400,
        max_points=300,
        pause=0.2
    )
    
    # Use a subset for faster experiment
    df = df.head(500)
    df['log_return'] = np.log(df['close'] / df['close'].shift(1))
    df = df.dropna()
    
    X = df['log_return'].values.reshape(-1, 1)
    
    print(f"Using {len(X)} observations for scaling test")
    
    # Define test configurations
    state_counts = [2, 3, 4]
    cov_types = ['diag', 'full']
    restarts = 4
    
    configs = []
    for n_states in state_counts:
        for cov_type in cov_types:
            for restart in range(restarts):
                configs.append((n_states, cov_type, restart))
    
    print(f"\nTotal configurations to test: {len(configs)}")
    print(f"State counts: {state_counts}")
    print(f"Covariance types: {cov_types}")
    print(f"Restarts per config: {restarts}")
    
    # Test different worker counts
    worker_counts = [1, 2, 4, 8]
    results = []
    
    for n_workers in worker_counts:
        print(f"\n{'='*60}")
        print(f"Testing with {n_workers} worker(s)")
        print(f"{'='*60}")
        
        start_time = time.time()
        
        if n_workers == 1:
            # Sequential execution
            results_sequential = []
            for n_states, cov_type, random_state in configs:
                result = fit_hmm_worker(X, n_states, cov_type, random_state)
                results_sequential.append(result)
            results_list = results_sequential
        else:
            # Parallel execution
            results_list = Parallel(n_jobs=n_workers)(
                delayed(fit_hmm_worker)(X, config[0], config[1], config[2])
                for config in configs
            )
        
        elapsed_time = time.time() - start_time
        
        # Calculate metrics
        total_fits = len(results_list)
        fits_per_second = total_fits / elapsed_time
        
        results.append({
            'workers': n_workers,
            'runtime_seconds': elapsed_time,
            'total_fits': total_fits,
            'fits_per_second': fits_per_second
        })
        
        print(f"Runtime: {elapsed_time:.2f}s")
        print(f"Total fits: {total_fits}")
        print(f"Fits per second: {fits_per_second:.2f}")
    
    # Calculate speedup and efficiency
    baseline_time = results[0]['runtime_seconds']
    baseline_fps = results[0]['fits_per_second']
    
    for result in results:
        if result['workers'] == 1:
            result['speedup'] = 1.0
            result['efficiency'] = 100.0
        else:
            result['speedup'] = result['fits_per_second'] / baseline_fps
            result['efficiency'] = (result['speedup'] / result['workers']) * 100
    
    # Create results DataFrame
    df_results = pd.DataFrame(results)
    
    # Save results
    output_dir = Path("reports/parallelization_experiment")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = output_dir / "cpu_scaling_results.csv"
    df_results.to_csv(output_file, index=False)
    
    print(f"\n✅ CPU scaling results saved to: {output_file}")
    print(f"\n📊 CPU Scaling Summary:")
    print(df_results.to_string(index=False))
    
    return df_results


if __name__ == "__main__":
    df = run_cpu_scaling_experiment()