# src/models/hmm_model.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
import time
from hmmlearn.hmm import GaussianHMM
from joblib import Parallel, delayed
from src.metrics import calculate_aic, calculate_bic, estimate_n_params

warnings.filterwarnings('ignore', category=UserWarning, module='hmmlearn')

REGIME_MAP = {
    "Low-return (bear-like)": '#d62728',  # Scientific Red
    "High-return (bull-like)": '#1f77b4', # Scientific Blue (often used for bull)
    "Neutral": '#7f7f7f'                 # Grey
}

def _fit_single_hmm(X, n_states, cov_type, n_iter, random_state):
    """Worker function for parallel HMM fitting."""
    model = GaussianHMM(
        n_components=n_states,
        covariance_type=cov_type,
        n_iter=n_iter,
        random_state=random_state,
        init_params='stmc'
    )
    try:
        model.fit(X)
        log_likelihood = model.score(X)
        n_params = estimate_n_params(model)
        aic = calculate_aic(log_likelihood, n_params)
        bic = calculate_bic(log_likelihood, n_params, len(X))
        return {
            'model': model,
            'aic': aic,
            'bic': bic,
            'log_likelihood': log_likelihood,
            'n_states': n_states,
            'cov_type': cov_type,
            'random_state': random_state
        }
    except Exception:
        return None

def optimize_hmm_parallel(X, n_states_range, cov_types, n_restarts=5, n_iter=300, n_jobs=None):
    """
    Perform parallel hyperparameter optimization for HMM.
    Matches the 'Task-Level Parallel Optimization' requirement of the thesis.
    Capped at 8 workers to prevent system instability.
    """
    if n_jobs is None:
        import os
        n_jobs = min(8, os.cpu_count() or 1)
        
    configs = []
    for n in n_states_range:
        for ct in cov_types:
            for seed in range(n_restarts):
                configs.append((n, ct, seed))
    
    start_time = time.time()
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_single_hmm)(X, n, ct, n_iter, seed) for n, ct, seed in configs
    )
    duration = time.time() - start_time
    
    # Filter None results
    results = [r for r in results if r is not None]
    
    if not results:
        raise ValueError("All HMM fitting attempts failed.")
        
    # Best model selection by BIC (standard scientific practice)
    best_result = min(results, key=lambda x: x['bic'])
    
    print(f"   → Parallel optimization finished in {duration:.2f}s ({len(results)} tasks)")
    print(f"   → Best config: n_states={best_result['n_states']}, cov={best_result['cov_type']}, BIC={best_result['bic']:.2f}")
    
    return best_result['model'], results, duration

def fit_global_hmm_multiple_sequences(X_sequences, n_states, cov_type, n_iter, random_state):
    """
    Fit a single global HMM on multiple independent sequences.
    
    This function trains one HMM parameter set that captures a shared latent regime
    structure across multiple assets (BTC, ETH, LTC). It preserves the sequences as
    independent by providing sequence lengths to the HMM training procedure, avoiding
    the incorrect approach of concatenating sequences and allowing spurious transitions
    between the final observation of one asset and the first observation of another.
    
    Args:
        X_sequences: List of numpy arrays, each containing features for one asset
        n_states: Number of hidden states
        cov_type: Covariance type ('full', 'diag', 'tied', 'spherical')
        n_iter: Maximum EM iterations
        random_state: Random seed for initialization
    
    Returns:
        model: Fitted GaussianHMM model
        results: Dictionary with BIC, AIC, log-likelihood, etc.
    """
    # Combine sequences into single array
    X_combined = np.vstack(X_sequences)
    
    # Sequence lengths for each asset
    lengths = [len(X) for X in X_sequences]
    
    # Fit global HMM with sequence lengths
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
            'cov_type': cov_type,  # Use consistent key name
            'random_state': random_state,
            'sequence_lengths': lengths,
            'total_observations': len(X_combined)
        }
    except Exception as e:
        print(f"Error fitting global HMM: {e}")
        return None


def optimize_global_hmm_parallel(X_sequences, n_states_range, cov_types, n_restarts=5, n_iter=300, n_jobs=None):
    """
    Perform parallel hyperparameter optimization for a global HMM on multiple sequences.
    
    This function searches for the best global HMM configuration that captures shared
    latent regime structure across multiple assets (BTC, ETH, LTC). It uses multiple
    random restarts to handle the HMM likelihood surface's multiple local optima.
    
    Args:
        X_sequences: List of numpy arrays, each containing features for one asset
        n_states_range: Range of state counts to test
        cov_types: List of covariance types to test
        n_restarts: Number of random restarts per configuration
        n_iter: Maximum EM iterations
        n_jobs: Number of parallel jobs
    
    Returns:
        best_model: Best HMM model across all configurations
        all_results: List of all fit results
        duration: Total computation time
    """
    start_time = time.time()
    
    # Generate all parameter combinations
    param_combinations = []
    for n_states in n_states_range:
        for cov_type in cov_types:
            for random_state in range(n_restarts):
                param_combinations.append((n_states, cov_type, random_state))
    
    # Limit workers to prevent system instability
    if n_jobs is None or n_jobs > 8:
        n_jobs = 8
    
    # Parallel fitting
    results = Parallel(n_jobs=n_jobs)(
        delayed(fit_global_hmm_multiple_sequences)(
            X_sequences, n_states, cov_type, n_iter, random_state
        )
        for n_states, cov_type, random_state in param_combinations
    )
    
    # Filter out failed fits
    valid_results = [r for r in results if r is not None]
    
    if not valid_results:
        raise ValueError("All HMM fits failed")
    
    # Find best model by BIC
    best_result = min(valid_results, key=lambda x: x['bic'])
    
    duration = time.time() - start_time
    
    return best_result['model'], valid_results, duration


def fit_hmm(X: np.ndarray, n_states: int, covariance_type: str, n_iter: int, random_state: int) -> GaussianHMM:
    """
    Fit HMM model (standard version without convergence tracking).
    
    Args:
        X: Training data
        n_states: Number of states
        covariance_type: Covariance type
        n_iter: Maximum EM iterations
        random_state: Random seed
    
    Returns:
        model: Fitted HMM model
    """
    model = GaussianHMM(
        n_components=n_states,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state,
        init_params='stmc'
    )
    model.fit(X)
    return model


def fit_hmm_with_convergence(X: np.ndarray, n_states: int, covariance_type: str, n_iter: int, random_state: int) -> tuple:
    """
    Fit HMM model with EM convergence tracking.
    
    Args:
        X: Training data
        n_states: Number of states
        covariance_type: Covariance type
        n_iter: Maximum EM iterations
        random_state: Random seed
    
    Returns:
        model: Fitted HMM model
    convergence_info: Dictionary with convergence metrics
    """
    convergence_info = {
        'n_states': n_states,
        'covariance_type': covariance_type,
        'n_iter': n_iter,
        'random_state': random_state,
        'iterations': [],
        'log_likelihoods': [],
        'converged': False,
        'final_iteration': None,
        'final_log_likelihood': None
    }
    
    # Track convergence by fitting with increasing iterations
    for i in range(1, n_iter + 1):
        temp_model = GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=i,
            random_state=random_state,
            init_params='stmc'
        )
        temp_model.fit(X)
        ll = temp_model.score(X)
        convergence_info['iterations'].append(i)
        convergence_info['log_likelihoods'].append(ll)
        
        # Check for convergence (log-likelihood change < threshold)
        if i > 1:
            ll_change = abs(convergence_info['log_likelihoods'][-1] - convergence_info['log_likelihoods'][-2])
            if ll_change < 1e-6:  # Convergence threshold
                convergence_info['converged'] = True
                convergence_info['final_iteration'] = i
                convergence_info['final_log_likelihood'] = ll
                break
    
    # Fit final model with full n_iter
    model = GaussianHMM(
        n_components=n_states,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state,
        init_params='stmc'
    )
    model.fit(X)
    convergence_info['final_log_likelihood'] = model.score(X)
    convergence_info['final_iteration'] = n_iter
    
    return model, convergence_info

def label_states_by_mean_return(model: GaussianHMM) -> tuple[dict[int, str], np.ndarray, np.ndarray]:
    """
    Label HMM states based on mean returns using training data only.
    
    CRITICAL: This function must be called on training data only.
    The resulting state labels must be frozen and saved for use on test data.
    Never re-compute state labels using test period data as this introduces
    look-ahead bias and invalidates the trading strategy evaluation.
    
    Args:
        model: Fitted HMM model (trained on training data only)
        
    Returns:
        labels: Dictionary mapping state numbers to regime labels
        state_means: Mean returns for each state (from training data)
        order: Ordering of states by mean return
    """
    state_means = model.means_[:, 0]
    order = np.argsort(state_means)
    n_states = len(state_means)

    labels = {}
    if n_states == 3:
        # Traditional 3-state labeling
        for rank, s in enumerate(order):
            if rank == 0:
                labels[s] = "Bear (Low-return)"
            elif rank == 1:
                labels[s] = "Neutral"
            else:
                labels[s] = "Bull (High-return)"
    elif n_states == 4:
        # More nuanced 4-state labeling
        for rank, s in enumerate(order):
            if rank == 0:
                labels[s] = "Strong Bear (Very Low)"
            elif rank == 1:
                labels[s] = "Bear (Low-return)"
            elif rank == 2:
                labels[s] = "Neutral"
            else:
                labels[s] = "Bull (High-return)"
    else:
        # Fallback for other numbers of states
        for rank, s in enumerate(order):
            if rank == 0:
                labels[s] = f"State {s} (Lowest)"
            elif rank == n_states - 1:
                labels[s] = f"State {s} (Highest)"
            else:
                labels[s] = f"State {s} (Mid-{rank})"
    
    return labels, state_means, order


def load_frozen_state_mapping(asset_name: str, data_dir: str = "data/processed") -> dict[int, str]:
    """
    Load frozen state mapping from training data.
    
    This function loads the state labels that were computed from training data
    and frozen for use on test data. This prevents look-ahead bias in regime
    interpretation during trading strategy evaluation.
    
    Args:
        asset_name: Name of the asset (e.g., "BTC-USD")
        data_dir: Directory containing the frozen state mapping file
        
    Returns:
        Dictionary mapping state numbers to regime labels (frozen from training)
        
    Raises:
        FileNotFoundError: If frozen state mapping file does not exist
        ValueError: If the mapping was not properly frozen from training data
    """
    import json
    from pathlib import Path
    
    filename = f"{asset_name.lower().replace('-', '_')}_frozen_state_mapping.json"
    filepath = Path(data_dir) / filename
    
    if not filepath.exists():
        raise FileNotFoundError(
            f"Frozen state mapping not found: {filepath}\n"
            f"Please run the training experiment to generate the frozen state mapping. "
            f"The mapping must be computed from training data and frozen for test use."
        )
    
    with open(filepath, 'r') as f:
        mapping_data = json.load(f)
    
    # Validate that the mapping was properly frozen from training data
    if not mapping_data.get('frozen_from_training', False):
        raise ValueError(
            f"State mapping in {filepath} was not properly frozen from training data. "
            f"This introduces look-ahead bias. Please regenerate the mapping using training data only."
        )
    
    # Convert state labels back to integer keys (JSON stores as strings)
    state_labels = {int(k): v for k, v in mapping_data['state_labels'].items()}
    
    return state_labels

def plot_price_with_regimes(df: pd.DataFrame, state_labels: dict[int, str], title: str, save_path: str = None) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    
    # Plot 1: Price with regime background shading
    ax1.plot(df.index, df["close"], color='black', linewidth=1, alpha=0.8, label='Price')
    
    # Add regime background shading
    for s, label in state_labels.items():
        mask = df["state"] == s
        if mask.any():
            # Find continuous blocks of the same regime
            regime_blocks = []
            in_regime = False
            start_idx = None
            
            for i, is_regime in enumerate(mask):
                if is_regime and not in_regime:
                    start_idx = i
                    in_regime = True
                elif not is_regime and in_regime:
                    regime_blocks.append((start_idx, i))
                    in_regime = False
            
            if in_regime:
                regime_blocks.append((start_idx, len(mask)))
            
            # Shade each block
            for start, end in regime_blocks:
                ax1.axvspan(df.index[start], df.index[end-1], 
                           alpha=0.2, color=REGIME_MAP.get(label, '#7f7f7f'), label=label if start == regime_blocks[0][0] else "")
    
    ax1.set_title(title, fontsize=16, fontweight='bold')
    ax1.set_ylabel("Close price (USD)", fontsize=12)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(axis='both', linestyle=':', alpha=0.6)
    
    # Plot 2: Regime timeline (step plot)
    # Handle both 3-state and 4-state models
    n_states = len(state_labels)
    if n_states == 4:
        regime_map = {'Strong Bear (Very Low)': 0, 'Bear (Low-return)': 1, 'Neutral': 2, 'Bull (High-return)': 3}
        ytick_labels = ['Strong Bear', 'Bear', 'Neutral', 'Bull']
    else:
        regime_map = {'Bear (Low-return)': 0, 'Neutral': 1, 'Bull (High-return)': 2}
        ytick_labels = ['Bear', 'Neutral', 'Bull']
    
    df_regime = df.copy()
    df_regime['regime_numeric'] = df_regime['state'].map({s: regime_map.get(label, 1) for s, label in state_labels.items()})
    
    ax2.step(df_regime.index, df_regime['regime_numeric'], where='post', 
             linewidth=1.5, color='#2ca02c', alpha=0.7)
    ax2.set_yticks(range(n_states))
    ax2.set_yticklabels(ytick_labels, fontsize=10)
    ax2.set_ylabel("Regime", fontsize=12)
    ax2.set_xlabel("Date", fontsize=12)
    ax2.grid(axis='y', linestyle=':', alpha=0.6)
    ax2.set_title("Regime Timeline", fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_state_probabilities(dates, state_probs, state_labels, save_path: str = None, window: int = 1):
    plt.figure(figsize=(15, 6))
    probs_df = pd.DataFrame(state_probs, index=dates)
    if window > 1:
        probs_df = probs_df.rolling(window=window).mean()
    
    # Assign consistent colors based on labels
    colors = [REGIME_MAP.get(state_labels[i], '#7f7f7f') for i in range(probs_df.shape[1])]
            
    plt.stackplot(dates, probs_df.T, labels=[state_labels[i] for i in range(probs_df.shape[1])], alpha=0.6, colors=colors)
    
    plt.title("Smoothed state probabilities", fontsize=16)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Probability", fontsize=12)
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.margins(x=0)
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_convergence(model: GaussianHMM, asset_name: str = "", save_path: str = None):
    plt.figure(figsize=(8, 5))
    history = model.monitor_.history
    plt.plot(range(1, len(history) + 1), history, marker='o', markersize=3)
    plt.title(f"{asset_name}: Log-likelihood per iteration", fontsize=14)
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("Log-likelihood", fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_performance_comparison(seq_time, par_time, save_path: str = None):
    plt.figure(figsize=(8, 5))
    methods = ['Sequential', 'Parallel']
    times = [seq_time, par_time]
    plt.bar(methods, times, color=['blue', 'green'])
    plt.title("HMM Optimization: Sequential vs. Parallel Execution Time")
    plt.ylabel("Execution Time (seconds)")
    for i, v in enumerate(times):
        plt.text(i, v + (max(times)*0.02), f"{v:.2f}s", ha='center', va='bottom')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_scaling_performance(worker_counts, speedups, save_path: str = None):
    plt.figure(figsize=(10, 6))
    plt.plot(worker_counts, speedups, marker='o', linestyle='-', color='#1f77b4', linewidth=2, label='Observed Speedup')
    plt.plot(worker_counts, worker_counts, linestyle='--', color='#7f7f7f', label='Linear Scaling')
    
    # Annotate points
    for x, y in zip(worker_counts, speedups):
        plt.annotate(f'{y:.2f}x', (x, y), textcoords="offset points", xytext=(0,10), ha='center')
        
    plt.title("Parallel Scaling Performance (Joblib, 8-Core Apple M-Series)", fontsize=14)
    plt.xlabel("Number of Workers (Processes)", fontsize=12)
    plt.ylabel("Speedup", fontsize=12)
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_execution_time_by_workers(worker_counts, execution_times, save_path: str = None):
    plt.figure(figsize=(10, 6))
    plt.bar([str(w) for w in worker_counts], execution_times, color='#1f77b4', alpha=0.7)
    plt.title("Execution Time by Number of Workers (BTC 2017-2020 Data)", fontsize=14)
    plt.xlabel("Number of Workers (Processes)", fontsize=12)
    plt.ylabel("Execution Time (seconds)", fontsize=12)
    
    # Annotate bars
    for i, t in enumerate(execution_times):
        plt.text(i, t + (max(execution_times)*0.02), f"{t:.2f}s", ha='center', va='bottom')
        
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_residuals(actual, forecast, asset_name: str = "", save_path: str = None):
    plt.figure(figsize=(10, 5))
    residuals = actual - forecast
    plt.plot(residuals, alpha=0.7)
    plt.axhline(0, color='red', linestyle='--', alpha=0.5)
    
    res_mean = np.mean(residuals)
    res_std = np.std(residuals)
    plt.title(f"{asset_name}: Forecast Residuals (Mean={res_mean:.2f}, Std={res_std:.2f})", fontsize=14)
    plt.xlabel("Time (steps)", fontsize=12)
    plt.ylabel("Residual (Actual - Forecast)", fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_regime_returns_distribution(df: pd.DataFrame, asset_name: str = "", save_path: str = None):
    plt.figure(figsize=(10, 6))
    
    for label in df['state_label'].unique():
        data = df[df['state_label'] == label]['log_return']
        color = REGIME_MAP.get(label, '#7f7f7f')
        plt.hist(data, bins=30, alpha=0.4, label=label, density=True, color=color)
        plt.axvline(data.mean(), color=color, linestyle='--', linewidth=1.5, label=f'{label} mean')
        
    plt.title(f"{asset_name}: Log-return distribution per regime", fontsize=14)
    plt.xlabel("Log-return", fontsize=12)
    plt.ylabel("Density", fontsize=12)
    plt.legend()
    plt.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_regime_statistics_table(stats_df: pd.DataFrame, asset_name: str = "", save_path: str = None):
    plt.figure(figsize=(10, 4))
    plt.axis('off')
    
    # Format the stats
    df_plot = stats_df.copy()
    # Ensure all columns are numeric for formatting
    for col in df_plot.columns:
        if df_plot[col].dtype == float:
            df_plot[col] = df_plot[col].round(2)
            
    plt.table(cellText=df_plot.values, colLabels=df_plot.columns, rowLabels=df_plot.index, loc='center', cellLoc='center')
    plt.title(f"{asset_name}: Regime Statistics", fontsize=16)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def plot_transition_matrix(model, asset_name: str = "", save_path: str = None):
    tm = model.transmat_
    plt.figure(figsize=(8, 6))
    plt.imshow(tm, cmap='Blues', interpolation='nearest', vmin=0, vmax=1)
    plt.colorbar()
    plt.title(f"Transition Matrix\n(0: Low-return, 1: Neutral, 2: High-return)", fontsize=14)
    plt.xlabel("To state")
    plt.ylabel("From state")
    for i in range(tm.shape[0]):
        for j in range(tm.shape[1]):
            plt.text(j, i, f"{tm[i, j]:.2f}", ha='center', va='center', color='black')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

def get_regime_statistics(df: pd.DataFrame) -> pd.DataFrame:
    stats = df.groupby('state_label')['close'].agg(['count', 'mean', 'std'])
    return stats

def one_step_ahead_forecast(model: GaussianHMM, X: np.ndarray, prices: pd.Series, train_size: int, plot: bool = True, save_path: str = None) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    X_train = X[:train_size]
    X_test = X[train_size:]
    dates = prices.index
    test_dates = dates[train_size:]

    model.fit(X_train)

    state_means = model.means_[:, 0]
    state_probs_test = model.predict_proba(X_test)
    expected_log_ret_t = (state_probs_test @ state_means.reshape(-1, 1)).ravel()

    actual_test_prices = prices.iloc[train_size:].values
    prev_prices = np.r_[prices.iloc[train_size - 1], actual_test_prices[:-1]]

    # Align prev_prices with expected_log_ret_t (remove first element)
    prev_prices_aligned = prev_prices[1:]  # Now same length as expected_log_ret_t
    
    forecast_prices = prev_prices_aligned * np.exp(expected_log_ret_t)
    
    # Clip extreme forecast values to prevent spikes
    # Allow forecasts to vary by at most 50% from previous price
    forecast_prices = np.clip(forecast_prices, prev_prices_aligned * 0.5, prev_prices_aligned * 1.5)
    
    rmse = np.sqrt(np.mean((forecast_prices - actual_test_prices) ** 2))

    if plot:
        plt.figure(figsize=(14, 6))
        plt.plot(test_dates, actual_test_prices, label="Actual", color="black")
        plt.plot(test_dates, forecast_prices, label="HMM forecast (naive)", color="#d62728", alpha=0.8)
        # Random walk: use same length as test_dates (shifted by 1)
        random_walk = prev_prices[1:]  # Remove the first element to match test_dates length
        plt.plot(test_dates, random_walk, label="Random walk", color="#555555", alpha=0.6, linestyle="--")
        plt.title("Out-of-sample 1-step-ahead price forecast")
        plt.xlabel("Date")
        plt.ylabel("Price (USD)")
        plt.legend()
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

    return rmse, actual_test_prices, forecast_prices, prev_prices

def plot_performance_table(metrics_df: pd.DataFrame, save_path: str = None):
    plt.figure(figsize=(10, 4))
    plt.axis('off')
    # Round metrics for better presentation
    df_plot = metrics_df.copy()
    for col in df_plot.columns:
        if df_plot[col].dtype == float:
            df_plot[col] = df_plot[col].round(4)
            
    plt.table(cellText=df_plot.values, colLabels=df_plot.columns, loc='center', cellLoc='center')
    plt.title("Overall Performance Metrics by Asset", fontsize=16)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
