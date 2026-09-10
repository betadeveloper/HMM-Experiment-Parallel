"""
Comprehensive Regime Analysis Module

This module provides detailed statistical analysis of HMM regimes including:
- Per-state statistics (returns, volatility, volume, duration, etc.)
- Formal statistical tests for state separation
- Transition matrix analysis with expected durations
- Regime stability quantification (ARI, VI, consistency metrics)
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import adjusted_rand_score, mutual_info_score
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class RegimeAnalyzer:
    """
    Comprehensive analysis of HMM regimes with formal statistical testing.
    """
    
    def __init__(self, df: pd.DataFrame, state_col: str = 'state'):
        """
        Initialize regime analyzer.
        
        Args:
            df: DataFrame with regime states and market data
            state_col: Column name for state assignments
        """
        self.df = df.copy()
        self.state_col = state_col
        self.n_states = df[state_col].nunique()
        
    def compute_per_state_statistics(self) -> pd.DataFrame:
        """
        Compute comprehensive statistics for each state.
        
        Returns:
            DataFrame with detailed statistics for each state
        """
        stats_list = []
        
        for state in sorted(self.df[self.state_col].unique()):
            state_data = self.df[self.df[self.state_col] == state]
            
            # Return statistics
            returns = state_data['log_return']
            mean_return = returns.mean()
            volatility = returns.std()
            median_return = returns.median()
            downside_deviation = returns[returns < 0].std() if (returns < 0).any() else 0.0
            
            # Sharpe-like statistic (mean/volatility)
            sharpe_like = mean_return / volatility if volatility > 0 else 0.0
            
            # Volume statistics
            volume = state_data['volume'].mean() if 'volume' in state_data.columns else np.nan
            
            # Frequency and duration
            frequency = len(state_data) / len(self.df)
            durations = self._compute_state_durations(state_data)
            avg_duration = np.mean(durations) if durations else 0.0
            
            # Additional statistics
            range_pct = state_data['range_pct'].mean() if 'range_pct' in state_data.columns else np.nan
            rolling_vol = state_data['rolling_vol'].mean() if 'rolling_vol' in state_data.columns else np.nan
            
            stats_list.append({
                'state': state,
                'mean_return': mean_return,
                'volatility': volatility,
                'median_return': median_return,
                'volume': volume,
                'downside_deviation': downside_deviation,
                'sharpe_like': sharpe_like,
                'frequency': frequency,
                'avg_duration': avg_duration,
                'range_pct': range_pct,
                'rolling_vol': rolling_vol,
                'n_observations': len(state_data)
            })
        
        return pd.DataFrame(stats_list).set_index('state')
    
    def _compute_state_durations(self, state_data: pd.DataFrame) -> List[int]:
        """Compute durations of consecutive state occurrences."""
        if len(state_data) == 0:
            return []
        
        durations = []
        current_duration = 1
        
        for i in range(1, len(state_data)):
            if state_data.index[i] == state_data.index[i-1] + pd.Timedelta(days=1):
                current_duration += 1
            else:
                durations.append(current_duration)
                current_duration = 1
        
        durations.append(current_duration)
        return durations
    
    def test_state_separation(self, metric: str = 'log_return') -> Dict:
        """
        Test whether states have significantly different means.
        
        H0: μ1 = μ2 = μ3 = ... (all state means are equal)
        H1: At least one state mean is different
        
        Args:
            metric: Column name to test (default: log_return)
            
        Returns:
            Dictionary with test results
        """
        # ANOVA test for equality of means
        groups = [self.df[self.df[self.state_col] == state][metric].dropna() 
                 for state in sorted(self.df[self.state_col].unique())]
        
        # Remove empty groups
        groups = [g for g in groups if len(g) > 0]
        
        if len(groups) < 2:
            return {
                'test': 'ANOVA',
                'statistic': np.nan,
                'p_value': np.nan,
                'significant': False,
                'note': 'Insufficient groups for test'
            }
        
        try:
            f_stat, p_value = stats.f_oneway(*groups)
            significant = p_value < 0.05
            
            # Pairwise comparisons
            pairwise_results = []
            for i in range(len(groups)):
                for j in range(i+1, len(groups)):
                    t_stat, p_pair = stats.ttest_ind(groups[i], groups[j])
                    pairwise_results.append({
                        'state_i': i,
                        'state_j': j,
                        't_statistic': t_stat,
                        'p_value': p_pair,
                        'significant': p_pair < 0.05
                    })
            
            return {
                'test': 'ANOVA',
                'statistic': f_stat,
                'p_value': p_value,
                'significant': significant,
                'interpretation': 'States have significantly different means' if significant else 'States do not have significantly different means',
                'pairwise_comparisons': pairwise_results
            }
        except Exception as e:
            return {
                'test': 'ANOVA',
                'statistic': np.nan,
                'p_value': np.nan,
                'significant': False,
                'error': str(e)
            }
    
    def compute_transition_matrix(self) -> Tuple[pd.DataFrame, Dict]:
        """
        Compute state transition matrix and expected durations.
        
        Returns:
            Tuple of (transition matrix DataFrame, expected durations dict)
        """
        # Get state sequence
        states = self.df[self.state_col].values
        n_states = self.n_states
        
        # Initialize transition matrix
        transition_matrix = np.zeros((n_states, n_states))
        
        # Count transitions
        for i in range(len(states) - 1):
            from_state = int(states[i])
            to_state = int(states[i + 1])
            transition_matrix[from_state, to_state] += 1
        
        # Normalize to get probabilities
        row_sums = transition_matrix.sum(axis=1)
        transition_probs = np.divide(transition_matrix, row_sums[:, np.newaxis], 
                                   where=row_sums[:, np.newaxis] > 0)
        
        # Create DataFrame
        transition_df = pd.DataFrame(
            transition_probs,
            index=[f'State {i}' for i in range(n_states)],
            columns=[f'State {i}' for i in range(n_states)]
        )
        
        # Compute expected durations: D_i = 1 / (1 - p_ii)
        expected_durations = {}
        for i in range(n_states):
            p_ii = transition_probs[i, i]
            if p_ii < 1.0:
                expected_duration = 1.0 / (1.0 - p_ii)
            else:
                expected_duration = np.inf  # Absorbing state
            expected_durations[f'State {i}'] = expected_duration
        
        return transition_df, expected_durations
    
    def analyze_regime_stability(self, other_state_sequences: List[np.ndarray]) -> Dict:
        """
        Quantify regime stability using multiple statistical measures.
        
        Args:
            other_state_sequences: List of state sequences from different windows/periods
            
        Returns:
            Dictionary with stability metrics
        """
        if not other_state_sequences:
            return {
                'adjusted_rand_index': np.nan,
                'variation_of_information': np.nan,
                'note': 'No other sequences provided for comparison'
            }
        
        base_sequence = self.df[self.state_col].values
        
        # Adjusted Rand Index (average over comparisons)
        ari_scores = []
        for seq in other_state_sequences:
            # Truncate to same length
            min_len = min(len(base_sequence), len(seq))
            ari = adjusted_rand_score(base_sequence[:min_len], seq[:min_len])
            ari_scores.append(ari)
        
        avg_ari = np.mean(ari_scores) if ari_scores else np.nan
        
        # Variation of Information
        vi_scores = []
        for seq in other_state_sequences:
            min_len = min(len(base_sequence), len(seq))
            vi = mutual_info_score(base_sequence[:min_len], seq[:min_len])
            vi_scores.append(vi)
        
        avg_vi = np.mean(vi_scores) if vi_scores else np.nan
        
        # State transition consistency
        transition_consistency = self._compute_transition_consistency(other_state_sequences)
        
        # State mean rank consistency
        mean_rank_consistency = self._compute_mean_rank_consistency(other_state_sequences)
        
        return {
            'adjusted_rand_index': avg_ari,
            'variation_of_information': avg_vi,
            'ari_interpretation': 'High stability' if avg_ari > 0.7 else 'Low stability' if avg_ari < 0.3 else 'Moderate stability',
            'transition_consistency': transition_consistency,
            'mean_rank_consistency': mean_rank_consistency,
            'individual_ari_scores': ari_scores,
            'individual_vi_scores': vi_scores
        }
    
    def _compute_transition_consistency(self, other_sequences: List[np.ndarray]) -> float:
        """Compute consistency of transition patterns across sequences."""
        # Simplified: Compare transition matrix similarities
        base_tm, _ = self.compute_transition_matrix()
        base_tm_values = base_tm.values.flatten()
        
        similarities = []
        for seq in other_sequences:
            # Create temporary dataframe for this sequence
            temp_df = self.df.copy()
            temp_df[self.state_col] = seq[:len(temp_df)]
            temp_analyzer = RegimeAnalyzer(temp_df, self.state_col)
            tm, _ = temp_analyzer.compute_transition_matrix()
            tm_values = tm.values.flatten()
            
            # Correlation between transition matrices
            if len(base_tm_values) == len(tm_values):
                corr = np.corrcoef(base_tm_values, tm_values)[0, 1]
                if not np.isnan(corr):
                    similarities.append(corr)
        
        return np.mean(similarities) if similarities else np.nan
    
    def _compute_mean_rank_consistency(self, other_sequences: List[np.ndarray]) -> float:
        """Compute consistency of state mean return rankings across sequences."""
        # Get base mean returns and ranking
        base_stats = self.compute_per_state_statistics()
        base_ranking = base_stats['mean_return'].rank().values
        
        rankings_similarity = []
        for seq in other_sequences:
            temp_df = self.df.copy()
            temp_df[self.state_col] = seq[:len(temp_df)]
            temp_analyzer = RegimeAnalyzer(temp_df, self.state_col)
            temp_stats = temp_analyzer.compute_per_state_statistics()
            
            # Align states (assuming same number of states)
            if len(temp_stats) == len(base_stats):
                temp_ranking = temp_stats['mean_return'].rank().values
                # Spearman correlation of rankings
                corr, _ = stats.spearmanr(base_ranking, temp_ranking)
                if not np.isnan(corr):
                    rankings_similarity.append(corr)
        
        return np.mean(rankings_similarity) if rankings_similarity else np.nan
    
    def generate_comprehensive_report(self) -> Dict:
        """
        Generate comprehensive regime analysis report.
        
        Returns:
            Dictionary with all analysis results
        """
        # Per-state statistics
        state_stats = self.compute_per_state_statistics()
        
        # State separation tests
        separation_test = self.test_state_separation('log_return')
        
        # Transition matrix and expected durations
        transition_matrix, expected_durations = self.compute_transition_matrix()
        
        return {
            'state_statistics': state_stats,
            'state_separation_test': separation_test,
            'transition_matrix': transition_matrix,
            'expected_durations': expected_durations,
            'n_states': self.n_states,
            'total_observations': len(self.df)
        }


def compare_regime_stability_across_windows(df_list: List[pd.DataFrame], 
                                           state_col: str = 'state') -> Dict:
    """
    Compare regime stability across multiple time windows.
    
    Args:
        df_list: List of DataFrames with state assignments for different windows
        state_col: Column name for state assignments
        
    Returns:
        Dictionary with stability comparison metrics
    """
    if len(df_list) < 2:
        return {'error': 'Need at least 2 windows for comparison'}
    
    # Use first window as reference
    analyzer = RegimeAnalyzer(df_list[0], state_col)
    other_sequences = [df[state_col].values for df in df_list[1:]]
    
    stability_results = analyzer.analyze_regime_stability(other_sequences)
    
    # Also compute per-window statistics
    window_stats = []
    for i, df in enumerate(df_list):
        temp_analyzer = RegimeAnalyzer(df, state_col)
        stats = temp_analyzer.compute_per_state_statistics()
        window_stats.append({
            'window': i,
            'statistics': stats
        })
    
    return {
        'stability_metrics': stability_results,
        'window_statistics': window_stats,
        'n_windows': len(df_list)
    }