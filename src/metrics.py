import numpy as np
from hmmlearn.hmm import GaussianHMM

def calculate_aic(log_likelihood, n_params):
    """Calculate Akaike Information Criterion."""
    return -2 * log_likelihood + 2 * n_params

def calculate_bic(log_likelihood, n_params, n_samples):
    """Calculate Bayesian Information Criterion."""
    return -2 * log_likelihood + n_params * np.log(n_samples)

def estimate_n_params(model: GaussianHMM) -> int:
    """Estimate the number of free parameters in the GaussianHMM."""
    n_states = model.n_components
    n_features = model.means_.shape[1]
    
    # Start probabilities
    n_params = n_states - 1
    # Transition matrix
    n_params += n_states * (n_states - 1)
    # Means
    n_params += n_states * n_features
    # Covariances
    if model.covariance_type == 'full':
        n_params += n_states * (n_features * (n_features + 1) / 2)
    elif model.covariance_type == 'diag':
        n_params += n_states * n_features
    elif model.covariance_type == 'tied':
        n_params += n_features * (n_features + 1) / 2
    elif model.covariance_type == 'spherical':
        n_params += n_states
        
    return int(n_params)

def diebold_mariano(actual, pred1, pred2, h=1, loss="SE"):
    """
    Diebold-Mariano test for forecast accuracy comparison.
    H0: The two forecasts have the same forecast accuracy.
    """
    e1 = (actual - pred1)
    e2 = (actual - pred2)
    
    if loss == "SE":
        d = e1**2 - e2**2
    elif loss == "AE":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError("loss must be 'SE' or 'AE'")
        
    mean_d = np.mean(d)
    T = len(d)
    
    # HAC-robust variance estimation (Newey-West with lag=h-1)
    # Simplified approach for h=1 (lag=0, just variance)
    # For h > 1, need Newey-West
    if h == 1:
        var_d = np.var(d, ddof=1)
    else:
        # Simple Newey-West implementation for h > 1
        var_d = 0
        for lag in range(h):
            gamma = np.cov(d[lag:], d[:-lag] if lag > 0 else d)[0, 1]
            var_d += gamma * (1 - lag/h)
        var_d *= 2
        var_d += np.var(d, ddof=1)

    if var_d <= 0:
        return 0.0, 1.0 # Cannot reject
    
    z = mean_d / np.sqrt(var_d / T)
    # Two-sided p-value
    from scipy import stats
    p_value = 2 * (1 - stats.norm.cdf(np.abs(z)))
    
    return z, p_value

def z_test_accuracy(actual, pred):
    """Z-test for forecast accuracy (testing if mean error is 0)"""
    errors = actual - pred
    mean_err = np.mean(errors)
    std_err = np.std(errors, ddof=1)
    if std_err == 0:
        return 0.0
    z = mean_err / (std_err / np.sqrt(len(errors)))
    return z

def calculate_hit_ratio(actual, pred):
    """Calculate directional accuracy (hit ratio)."""
    # Assuming pred is a price forecast, compare directional movement with actual
    actual_returns = np.diff(actual)
    pred_returns = np.diff(pred)
    hits = np.sign(actual_returns) == np.sign(pred_returns)
    return np.mean(hits)

def calculate_mape(actual, pred):
    """Calculate Mean Absolute Percentage Error."""
    return np.mean(np.abs((actual - pred) / actual)) * 100

def calculate_rmse(actual, pred):
    """Calculate Root Mean Squared Error."""
    return np.sqrt(np.mean((actual - pred)**2))

def calculate_nrmse(actual, pred):
    """Calculate Normalized Root Mean Squared Error (RMSE divided by range)."""
    rmse = calculate_rmse(actual, pred)
    return rmse / (np.max(actual) - np.min(actual))
