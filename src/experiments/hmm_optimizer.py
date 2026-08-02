import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from src.models.hmm_model import fit_hmm, one_step_ahead_forecast
from sklearn.base import clone
from src.metrics import estimate_n_params, calculate_aic, calculate_bic

def optimize_hmm_hyperparameters(X, prices, param_grid, n_jobs=None):
    """
    Parallel hyperparameter optimization for HMM.
    param_grid: dict of parameter lists.
    Capped at 8 workers to prevent system instability.
    Selection criterion: BIC (Bayesian Information Criterion) - standard scientific practice.
    """
    if n_jobs is None or n_jobs == -1:
        import os
        n_jobs = min(8, os.cpu_count() or 1)
    
    # Generate all combinations of parameters
    import itertools
    keys = param_grid.keys()
    values = param_grid.values()
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    
    print(f"🚀 Running {len(combinations)} parameter combinations in parallel...")
    
    def evaluate_combination(params):
        try:
            # We need to split data here too, based on training split if needed
            # For simplicity, I will use a fixed train_size for all evaluations
            train_size = int(0.8 * len(X))
            
            # Using the fit_hmm function
            # Since fit_hmm returns a fitted model, I will use it
            model = fit_hmm(
                X[:train_size],
                n_states=params['n_states'],
                covariance_type=params['covariance_type'],
                n_iter=params.get('n_iter', 300),  # Use n_iter from params if available
                random_state=42
            )
            
            # Calculate metrics
            log_likelihood = model.score(X[:train_size])
            n_params = estimate_n_params(model)
            aic = calculate_aic(log_likelihood, n_params)
            bic = calculate_bic(log_likelihood, n_params, train_size)
            
            # Calculate RMSE
            rmse, _, _, _ = one_step_ahead_forecast(model, X, prices, train_size=train_size, plot=False)
            
            return {'params': params, 'rmse': rmse, 'aic': aic, 'bic': bic}
        except Exception as e:
            return {'params': params, 'error': str(e)}

    # Use default backend (loky) for stability.
    results = Parallel(n_jobs=n_jobs)(delayed(evaluate_combination)(params) for params in combinations)
    
    return results
