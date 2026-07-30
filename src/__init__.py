"""
PHMM - Price Hidden Markov Model for cryptocurrency regime detection.

This package provides tools for:
- Loading cryptocurrency price data from Coinbase
- Building features for HMM modeling
- Fitting Hidden Markov Models to detect market regimes
- Visualizing results and making forecasts
"""

from .config import DataConfig, HMMConfig
from .data_loader import fetch_coinbase_candles
from .features import build_features
from .models import fit_hmm, label_states_by_mean_return, plot_price_with_regimes, plot_state_probabilities, one_step_ahead_forecast

__all__ = [
    "DataConfig",
    "HMMConfig", 
    "fetch_coinbase_candles",
    "build_features",
    "fit_hmm",
    "label_states_by_mean_return",
    "plot_price_with_regimes",
    "plot_state_probabilities",
    "one_step_ahead_forecast"
]