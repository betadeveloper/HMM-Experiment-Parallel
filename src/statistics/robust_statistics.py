"""
Robust Statistical Testing for Financial Returns

This module implements robust statistical tests that account for the properties
of financial returns: autocorrelation, heteroskedasticity, non-normality, fat tails.

Methods implemented:
- Block bootstrap for Sharpe ratio significance
- Stationary bootstrap
- HAC (Newey-West) standard errors
- Permutation tests
- Deflated Sharpe Ratio (DSR)

These methods are more appropriate than simple t-tests for financial time series.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from scipy import stats
import warnings
warnings.simplefilter('ignore')


class BlockBootstrap:
    """
    Block bootstrap for robust statistical inference on financial returns.
    
    Accounts for autocorrelation and heteroskedasticity in financial time series.
    """
    
    def __init__(self, block_length: int = 20, n_bootstrap: int = 1000, random_state: int = 42):
        """
        Initialize block bootstrap.
        
        Args:
            block_length: Length of blocks for bootstrap (default: 20 trading days)
            n_bootstrap: Number of bootstrap iterations
            random_state: Random seed for reproducibility
        """
        self.block_length = block_length
        self.n_bootstrap = n_bootstrap
        self.random_state = random_state
        np.random.seed(random_state)
    
    def stationary_bootstrap(self, returns: np.ndarray) -> np.ndarray:
        """
        Stationary bootstrap (Politis & Romano, 1994).
        
        Randomly varies block length using geometric distribution,
        preserving stationarity of the original series.
        
        Args:
            returns: Array of returns
            
        Returns:
            Bootstrap sample of returns
        """
        n = len(returns)
        bootstrap_sample = []
        current_idx = np.random.randint(0, n)
        
        while len(bootstrap_sample) < n:
            # Random block length from geometric distribution
            block_l = np.random.geometric(1.0 / self.block_length)
            block_l = min(block_l, n - len(bootstrap_sample))
            
            # Add block to sample
            for _ in range(block_l):
                bootstrap_sample.append(returns[current_idx])
                current_idx = (current_idx + 1) % n
                
                # With probability 1/block_length, jump to random position
                if np.random.random() < 1.0 / self.block_length:
                    current_idx = np.random.randint(0, n)
        
        return np.array(bootstrap_sample[:n])
    
    def moving_block_bootstrap(self, returns: np.ndarray) -> np.ndarray:
        """
        Moving block bootstrap (Künsch, 1989).
        
        Uses fixed-length blocks randomly sampled from the series.
        
        Args:
            returns: Array of returns
            
        Returns:
            Bootstrap sample of returns
        """
        n = len(returns)
        n_blocks = int(np.ceil(n / self.block_length))
        
        # Create all possible blocks
        blocks = []
        for i in range(n - self.block_length + 1):
            blocks.append(returns[i:i + self.block_length])
        
        # Randomly sample blocks
        selected_blocks = np.random.choice(len(blocks), size=n_blocks, replace=True)
        
        # Concatenate blocks
        bootstrap_sample = []
        for block_idx in selected_blocks:
            bootstrap_sample.extend(blocks[block_idx])
        
        return np.array(bootstrap_sample[:n])
    
    def test_sharpe_significance(self, strategy_returns: np.ndarray, 
                                 benchmark_returns: Optional[np.ndarray] = None) -> Dict:
        """
        Test Sharpe ratio significance using block bootstrap.
        
        H0: Sharpe ratio = 0 (or equal to benchmark)
        H1: Sharpe ratio ≠ 0 (or different from benchmark)
        
        Args:
            strategy_returns: Strategy returns
            benchmark_returns: Optional benchmark returns for comparison
            
        Returns:
            Dictionary with test results
        """
        # Calculate observed Sharpe ratio
        observed_sharpe = self._calculate_sharpe(strategy_returns)
        
        if benchmark_returns is not None:
            # Test difference from benchmark
            observed_diff = observed_sharpe - self._calculate_sharpe(benchmark_returns)
            returns_to_bootstrap = strategy_returns - benchmark_returns
        else:
            # Test against zero
            observed_diff = observed_sharpe
            returns_to_bootstrap = strategy_returns
        
        # Block bootstrap
        bootstrap_sharpe_ratios = []
        for _ in range(self.n_bootstrap):
            bootstrap_sample = self.stationary_bootstrap(returns_to_bootstrap)
            bootstrap_sharpe = self._calculate_sharpe(bootstrap_sample)
            bootstrap_sharpe_ratios.append(bootstrap_sharpe)
        
        bootstrap_sharpe_ratios = np.array(bootstrap_sharpe_ratios)
        
        # Calculate p-value (two-tailed)
        if benchmark_returns is not None:
            # Test: observed difference is significant
            p_value = 2 * min(
                np.mean(bootstrap_sharpe_ratios >= observed_diff),
                np.mean(bootstrap_sharpe_ratios <= -observed_diff)
            )
        else:
            # Test: Sharpe ratio is significantly different from zero
            p_value = 2 * min(
                np.mean(bootstrap_sharpe_ratios >= observed_sharpe),
                np.mean(bootstrap_sharpe_ratios <= -observed_sharpe)
            )
        
        # Calculate confidence interval
        ci_lower = np.percentile(bootstrap_sharpe_ratios, 2.5)
        ci_upper = np.percentile(bootstrap_sharpe_ratios, 97.5)
        
        return {
            'observed_sharpe': observed_sharpe,
            'observed_difference': observed_diff if benchmark_returns is not None else None,
            'bootstrap_mean': np.mean(bootstrap_sharpe_ratios),
            'bootstrap_std': np.std(bootstrap_sharpe_ratios),
            'confidence_interval': (ci_lower, ci_upper),
            'p_value': p_value,
            'significant': p_value < 0.05,
            'n_bootstrap': self.n_bootstrap,
            'block_length': self.block_length,
            'method': 'stationary_block_bootstrap'
        }
    
    def _calculate_sharpe(self, returns: np.ndarray, annualization_factor: float = 252) -> float:
        """
        Calculate Sharpe ratio.
        
        Args:
            returns: Array of returns
            annualization_factor: Annualization factor (252 for daily returns)
            
        Returns:
            Sharpe ratio
        """
        if len(returns) == 0 or np.std(returns) == 0:
            return 0.0
        
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        # Annualized Sharpe ratio
        sharpe = (mean_return / std_return) * np.sqrt(annualization_factor)
        
        return sharpe


class NeweyWestHAC:
    """
    Heteroskedasticity and Autocorrelation Consistent (HAC) standard errors
    using Newey-West estimator.
    """
    
    def __init__(self, max_lags: Optional[int] = None):
        """
        Initialize Newey-West HAC estimator.
        
        Args:
            max_lags: Maximum number of lags (default: floor(4*(n/100)^(2/9)))
        """
        self.max_lags = max_lags
    
    def calculate_hac_std_error(self, returns: np.ndarray) -> float:
        """
        Calculate Newey-West HAC standard error for mean return.
        
        Args:
            returns: Array of returns
            
        Returns:
            HAC standard error
        """
        n = len(returns)
        
        if self.max_lags is None:
            # Newey-West automatic lag selection
            self.max_lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
        
        # Calculate sample mean
        mean_return = np.mean(returns)
        
        # Calculate centered returns
        centered_returns = returns - mean_return
        
        # Calculate variance term
        gamma_0 = np.sum(centered_returns ** 2) / n
        
        # Calculate autocovariance terms
        hac_variance = gamma_0
        
        for lag in range(1, self.max_lags + 1):
            if lag >= n:
                break
            
            # Calculate autocovariance at lag
            gamma_lag = np.sum(centered_returns[lag:] * centered_returns[:-lag]) / n
            
            # Newey-West weights: 1 - lag/(L+1)
            weight = 1 - lag / (self.max_lags + 1)
            
            hac_variance += 2 * weight * gamma_lag
        
        # HAC standard error
        hac_std_error = np.sqrt(hac_variance / n)
        
        return hac_std_error
    
    def test_mean_significance(self, returns: np.ndarray) -> Dict:
        """
        Test if mean return is significantly different from zero using HAC standard errors.
        
        Args:
            returns: Array of returns
            
        Returns:
            Dictionary with test results
        """
        mean_return = np.mean(returns)
        hac_std_error = self.calculate_hac_std_error(returns)
        
        # t-statistic
        t_stat = mean_return / hac_std_error
        
        # p-value (two-tailed)
        p_value = 2 * (1 - stats.norm.cdf(abs(t_stat)))
        
        return {
            'mean_return': mean_return,
            'hac_std_error': hac_std_error,
            't_statistic': t_stat,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'max_lags': self.max_lags,
            'method': 'Newey-West HAC'
        }


class DeflatedSharpeRatio:
    """
    Deflated Sharpe Ratio (DSR) adjusts for multiple testing bias.
    
    When testing many strategies, some will appear significant by chance.
    DSR accounts for this by comparing to the distribution of maximum Sharpe ratios
    from random strategies.
    
    Reference: Bailey, D., & López de Prado, M. (2014). "The Deflated Sharpe Ratio"
    """
    
    def __init__(self, n_trials: int, n_observations: int):
        """
        Initialize DSR calculator.
        
        Args:
            n_trials: Number of strategy trials tested
            n_observations: Number of observations in the test period
        """
        self.n_trials = n_trials
        self.n_observations = n_observations
    
    def calculate_dsr(self, sharpe_ratio: np.ndarray, benchmark_sharpe: float = 0.0) -> Dict:
        """
        Calculate Deflated Sharpe Ratio.
        
        Args:
            sharpe_ratio: Observed Sharpe ratio
            benchmark_sharpe: Benchmark Sharpe ratio (default: 0)
            
        Returns:
            Dictionary with DSR results
        """
        # Expected maximum Sharpe ratio under null hypothesis
        E_S_max = self._expected_max_sharpe(benchmark_sharpe)
        
        # Deflated Sharpe Ratio
        if E_S_max > 0:
            dsr = (sharpe_ratio - E_S_max) / np.sqrt(1 - self._variance_max_sharpe())
        else:
            dsr = sharpe_ratio
        
        # Probability that observed Sharpe exceeds expected maximum
        p_value = 1 - stats.norm.cdf(dsr)
        
        return {
            'observed_sharpe': sharpe_ratio,
            'expected_max_sharpe': E_S_max,
            'deflated_sharpe': dsr,
            'p_value': p_value,
            'significant': p_value < 0.05,
            'n_trials': self.n_trials,
            'method': 'Deflated Sharpe Ratio'
        }
    
    def _expected_max_sharpe(self, benchmark_sharpe: float) -> float:
        """
        Calculate expected maximum Sharpe ratio under null hypothesis.
        
        Uses formula from Bailey & López de Prado (2014).
        """
        # Simplified approximation
        gamma = 0.577  # Euler-Mascheroni constant
        m = self.n_trials
        n = self.n_observations
        
        # Expected maximum Sharpe
        E_S_max = benchmark_sharpe + np.sqrt(2 * np.log(m)) * (1 - gamma / np.log(m)) / np.sqrt(n)
        
        return E_S_max
    
    def _variance_max_sharpe(self) -> float:
        """
        Calculate variance of maximum Sharpe ratio under null hypothesis.
        """
        m = self.n_trials
        n = self.n_observations
        
        # Variance approximation
        var_S_max = (np.pi ** 2 / 6) / (n * np.log(m))
        
        return var_S_max


class PermutationTest:
    """
    Permutation test for comparing two strategies.
    
    Randomly permutes returns to test if observed performance is significant.
    """
    
    def __init__(self, n_permutations: int = 1000, random_state: int = 42):
        """
        Initialize permutation test.
        
        Args:
            n_permutations: Number of permutation iterations
            random_state: Random seed for reproducibility
        """
        self.n_permutations = n_permutations
        self.random_state = random_state
        np.random.seed(random_state)
    
    def test_strategy_difference(self, returns_a: np.ndarray, 
                                 returns_b: np.ndarray) -> Dict:
        """
        Test if difference between two strategies is significant using permutation test.
        
        H0: No difference between strategies
        H1: Strategies have different performance
        
        Args:
            returns_a: Returns of strategy A
            returns_b: Returns of strategy B
            
        Returns:
            Dictionary with test results
        """
        # Ensure same length
        min_len = min(len(returns_a), len(returns_b))
        returns_a = returns_a[:min_len]
        returns_b = returns_b[:min_len]
        
        # Observed difference (e.g., mean return)
        observed_diff = np.mean(returns_a) - np.mean(returns_b)
        
        # Permutation test
        permutation_diffs = []
        combined = np.concatenate([returns_a, returns_b])
        
        for _ in range(self.n_permutations):
            # Randomly permute combined returns
            np.random.shuffle(combined)
            
            # Split into two groups
            perm_a = combined[:len(returns_a)]
            perm_b = combined[len(returns_a):]
            
            # Calculate difference
            perm_diff = np.mean(perm_a) - np.mean(perm_b)
            permutation_diffs.append(perm_diff)
        
        permutation_diffs = np.array(permutation_diffs)
        
        # Calculate p-value (two-tailed)
        p_value = 2 * min(
            np.mean(permutation_diffs >= observed_diff),
            np.mean(permutation_diffs <= -observed_diff)
        )
        
        return {
            'observed_difference': observed_diff,
            'permutation_mean': np.mean(permutation_diffs),
            'permutation_std': np.std(permutation_diffs),
            'p_value': p_value,
            'significant': p_value < 0.05,
            'n_permutations': self.n_permutations,
            'method': 'Permutation Test'
        }


def robust_statistical_analysis(strategy_returns: np.ndarray,
                                benchmark_returns: Optional[np.ndarray] = None,
                                n_bootstrap: int = 1000,
                                block_length: int = 20) -> Dict:
    """
    Comprehensive robust statistical analysis using multiple methods.
    
    Args:
        strategy_returns: Strategy returns
        benchmark_returns: Optional benchmark returns
        n_bootstrap: Number of bootstrap iterations
        block_length: Block length for bootstrap
        
    Returns:
        Dictionary with results from all methods
    """
    results = {}
    
    # Block bootstrap
    bb = BlockBootstrap(block_length=block_length, n_bootstrap=n_bootstrap)
    results['block_bootstrap'] = bb.test_sharpe_significance(strategy_returns, benchmark_returns)
    
    # Newey-West HAC
    nw = NeweyWestHAC()
    results['newey_west'] = nw.test_mean_significance(strategy_returns)
    
    # Permutation test (if benchmark provided)
    if benchmark_returns is not None:
        pt = PermutationTest(n_permutations=n_bootstrap)
        results['permutation'] = pt.test_strategy_difference(strategy_returns, benchmark_returns)
    
    return results