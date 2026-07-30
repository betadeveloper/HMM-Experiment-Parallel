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

def fit_hmm(X: np.ndarray, n_states: int, covariance_type: str, n_iter: int, random_state: int) -> GaussianHMM:
    model = GaussianHMM(
        n_components=n_states,
        covariance_type=covariance_type,
        n_iter=n_iter,
        random_state=random_state,
        init_params='stmc'
    )
    model.fit(X)
    return model

def label_states_by_mean_return(model: GaussianHMM) -> tuple[dict[int, str], np.ndarray, np.ndarray]:
    state_means = model.means_[:, 0]
    order = np.argsort(state_means)

    labels = {}
    for rank, s in enumerate(order):
        if rank == 0:
            labels[s] = "Low-return (bear-like)"
        elif rank == 1:
            labels[s] = "Neutral"
        else:
            labels[s] = "High-return (bull-like)"
    return labels, state_means, order

def plot_price_with_regimes(df: pd.DataFrame, state_labels: dict[int, str], title: str, save_path: str = None) -> None:
    plt.figure(figsize=(14, 6))
    for s, label in state_labels.items():
        mask = df["state"] == s
        plt.plot(df.index[mask], df["close"][mask], ".", label=label, color=REGIME_MAP.get(label, '#7f7f7f'), alpha=0.6)
    plt.title(title, fontsize=16)
    plt.xlabel("Date", fontsize=12)
    plt.ylabel("Close price (USD)", fontsize=12)
    plt.legend()
    plt.grid(axis='both', linestyle=':', alpha=0.6)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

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

    forecast_prices = prev_prices * np.exp(expected_log_ret_t)
    rmse = np.sqrt(np.mean((forecast_prices - actual_test_prices) ** 2))

    if plot:
        plt.figure(figsize=(14, 6))
        plt.plot(test_dates, actual_test_prices, label="Actual", color="black")
        plt.plot(test_dates, forecast_prices, label="HMM forecast (naive)", color="#d62728", alpha=0.8)
        plt.plot(test_dates, prev_prices, label="Random walk", color="#555555", alpha=0.6, linestyle="--")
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
