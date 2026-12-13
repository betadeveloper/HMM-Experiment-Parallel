from __future__ import annotations

"""
STANDARD GAUSSIAN MIXTURE MODEL (GMM) EXPERIMENT - HOURLY DATA
For Cryptocurrency Regime Identification

Protocol
--------
- BTC-USD, ETH-USD, LTC-USD
- HOURLY candles (3600 second granularity)
- GMM fitted jointly to three independent sequences
- 60/20/20 chronological train/validation/test split
- Search dimensions: 5 components (2-6) × 4 covariance types (full, diag, tied, spherical)
- 5 random initializations per configuration
- Maximum EM iterations: 500
- Training-only standardisation
- Model selection: minimum training-set BIC within the GMM candidate set
- Primary focus: Regime identification and component characterization
- Supplementary: GMM-based one-step-ahead return forecasting (component-conditioned)

GMM MODEL
---------
The GMM assumes:
p(x_t) = Σ_{k=1}^{K} π_k N(x_t | μ_k, Σ_k)

where:
- K is the number of mixture components
- π_k is the mixing weight of component k
- μ_k is the component mean
- Σ_k is the component covariance matrix

Unlike HMMs, GMMs do not model temporal transitions. They identify
statistical clusters in the observation space.

PRIMARY EVALUATION
------------------
- Component mean return: Characterize each regime
- Component return volatility: Distinguish risk conditions
- Component occupancy: Show how frequently each regime occurs
- Component covariance: Describe relationships between features
- Consecutive component duration: Describe empirical persistence
- Posterior membership probabilities: Show uncertainty in regime assignments

SUPPLEMENTARY EVALUATION
------------------------
GMM-based one-step-ahead return forecasting using component-conditioned
expected returns estimated from training data only.

COMPARISON PURPOSE
------------------
This GMM experiment provides a direct comparison with the HMM experiments:
- Optimized HMM vs GMM: value of modelling temporal dependence
- GMM vs Random Walk: whether mixture model improves on simple benchmark

The comparison tests whether the explicit temporal structure of HMMs
(transition matrix) provides predictive advantages over a standard GMM
that only models statistical clusters in the observation space.
"""

import json
import math
import time
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import sys
from pathlib import Path

# Suppress numerical warnings
warnings.filterwarnings("ignore", message=".*overflow encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*divide by zero encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in softmax.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

from src.data_loader import fetch_coinbase_candles

# Suppress numpy warnings
warnings.filterwarnings("ignore", message=".*divide by zero encountered in matmul")
warnings.filterwarnings("ignore", message=".*overflow encountered in matmul")
warnings.filterwarnings("ignore", message=".*invalid value encountered in matmul")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class GMMExperimentConfig:
    assets: Tuple[str, ...] = ("BTC-USD", "ETH-USD", "LTC-USD")
    start_date: str = "2024-01-01T00:00:00Z"
    end_date: str = "2026-01-01T00:00:00Z"

    # GMM search dimensions (same as HMM)
    n_components_range: Tuple[int, ...] = (2, 3, 4, 5, 6)
    covariance_types: Tuple[str, ...] = ("full", "diag", "tied", "spherical")
    n_restarts: int = 5
    max_iter: int = 500
    random_seed: int = 20260910

    # Predefined degeneracy rule: reject fits where any component's mixing
    # weight falls below this threshold (effectively empty / collapsed
    # component, e.g. a spike fitted to a handful of outliers).
    min_component_weight: float = 0.01

    train_fraction: float = 0.60
    validation_fraction: float = 0.20

    rolling_vol_window: int = 24  # 24 hours = 1 day for hourly data
    granularity: int = 3600  # Hourly candles in seconds

    output_dir: str = "reports/gmm_experiment_hourly"
    
    # Trading backtest configuration (same as HMM)
    enable_trading_backtest: bool = True
    transaction_fee_bps: float = 7.0  # Fee component
    slippage_bps: float = 3.0  # Slippage component
    min_holding_periods: int = 3  # Minimum holding period in hours


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

class GMMThesisExperiment:

    FEATURE_COLS = [
        "log_return",
        "range_pct",
        "vol_change",
        "rolling_vol",
    ]

    def __init__(self, config: GMMExperimentConfig = GMMExperimentConfig()):
        self.cfg = config
        self.assets = list(config.assets)

        self.output_dir = Path(config.output_dir)
        self.data_dir = self.output_dir / "data"
        self.model_dir = self.output_dir / "models"
        self.result_dir = self.output_dir / "results"
        self.forecast_dir = self.output_dir / "forecasts"
        self.regime_dir = self.output_dir / "regimes"

        for d in [
            self.output_dir,
            self.data_dir,
            self.model_dir,
            self.result_dir,
            self.forecast_dir,
            self.regime_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Data
    # -----------------------------------------------------------------------

    def load_data(self) -> Dict[str, pd.DataFrame]:
        print("\n" + "=" * 80)
        print("LOADING HOURLY DATA (GMM)")
        print("=" * 80)

        asset_data = {}

        for asset in self.assets:
            print(f"\nLoading {asset} hourly candles...")

            df = fetch_coinbase_candles(
                product_id=asset,
                start_iso=self.cfg.start_date,
                end_iso=self.cfg.end_date,
                granularity=self.cfg.granularity,
                max_points=300,
                pause=0.2,
            )

            df = df.copy()
            df.index = pd.to_datetime(df.index, utc=True)
            df = df.sort_index()

            # Features are causal: every feature at t uses information at or
            # before t. No future observations are used.
            df["log_return"] = np.log(df["close"] / df["close"].shift(1))
            df["range_pct"] = (df["high"] - df["low"]) / df["close"]
            df["vol_change"] = df["volume"].pct_change()
            df["rolling_vol"] = (
                df["log_return"]
                .rolling(window=self.cfg.rolling_vol_window)
                .std()
            )

            df = df.dropna(subset=self.FEATURE_COLS).copy()

            if df.empty:
                raise ValueError(f"No usable observations for {asset}")

            # DATA INTEGRITY: Ensure unique timestamps
            if df.index.nunique() != len(df):
                duplicates = len(df) - df.index.nunique()
                dup_times = df[df.index.duplicated(keep=False)].index.unique()
                raise ValueError(
                    f"{asset}: Data contains {duplicates} duplicate timestamps. "
                    f"Duplicate dates: {dup_times}. "
                    f"All timestamps must be unique."
                )

            print(f"  {asset}: {len(df)} usable observations")
            asset_data[asset] = df

        return asset_data

    def split_data(
        self, asset_data: Dict[str, pd.DataFrame]
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:
        print("\n" + "=" * 80)
        print("SPLITTING DATA (GMM)")
        print("=" * 80)

        train_data = {}
        val_data = {}
        test_data = {}

        for asset, df in asset_data.items():
            n_total = len(df)
            n_train = int(n_total * self.cfg.train_fraction)
            n_val = int(n_total * self.cfg.validation_fraction)

            train_df = df.iloc[:n_train].copy()
            val_df = df.iloc[n_train : n_train + n_val].copy()
            test_df = df.iloc[n_train + n_val :].copy()

            train_data[asset] = train_df
            val_data[asset] = val_df
            test_data[asset] = test_df

            print(f"\n{asset}:")
            print(f"  Train: {len(train_df)} ({train_df.index[0]} to {train_df.index[-1]})")
            print(f"  Validation: {len(val_df)} ({val_df.index[0]} to {val_df.index[-1]})")
            print(f"  Test: {len(test_df)} ({test_df.index[0]} to {test_df.index[-1]})")

        return train_data, val_data, test_data

    def fit_standardizer(
        self, train_data: Dict[str, pd.DataFrame]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Fit standardizer for each feature (asset-specific)."""
        print("\n" + "=" * 80)
        print("FITTING STANDARDIZER (GMM)")
        print("=" * 80)

        # For GMM, we standardize all features, not just log_return
        feature_means = {}
        feature_stds = {}

        for feature in self.FEATURE_COLS:
            all_values = []
            for asset, df in train_data.items():
                all_values.extend(df[feature].dropna().tolist())

            all_values = np.asarray(all_values)
            feature_means[feature] = float(np.mean(all_values))
            feature_stds[feature] = float(np.std(all_values))

            print(f"{feature}: mean={feature_means[feature]:.8f}, std={feature_stds[feature]:.8f}")

        return feature_means, feature_stds

    def standardize_sequence(
        self,
        df: pd.DataFrame,
        feature_means: Dict[str, float],
        feature_stds: Dict[str, float],
    ) -> np.ndarray:
        """Standardize all features."""
        df_std = df.copy()
        for feature in self.FEATURE_COLS:
            df_std[feature] = (df_std[feature] - feature_means[feature]) / feature_stds[feature]
        return df_std[self.FEATURE_COLS].to_numpy(dtype=float)

    # -----------------------------------------------------------------------
    # GMM parameter count / information criteria
    # -----------------------------------------------------------------------

    @staticmethod
    def covariance_parameter_count(
        n_components: int, n_features: int, covariance_type: str
    ) -> int:
        if covariance_type == "full":
            return n_components * n_features * (n_features + 1) // 2
        if covariance_type == "diag":
            return n_components * n_features
        if covariance_type == "tied":
            return n_features * (n_features + 1) // 2
        if covariance_type == "spherical":
            return n_components

        raise ValueError(f"Unknown covariance type: {covariance_type}")

    @classmethod
    def estimate_n_params(cls, model: GaussianMixture) -> int:
        k = model.n_components
        d = model.means_.shape[1] if model.means_.ndim == 2 else 1

        # Mixing weights: k - 1 (since they sum to 1)
        # Means: k * d
        # Covariance parameters depend on covariance_type
        return (
            (k - 1)
            + k * d
            + cls.covariance_parameter_count(k, d, model.covariance_type)
        )

    @staticmethod
    def calculate_aic(log_likelihood: float, n_params: int) -> float:
        return -2.0 * log_likelihood + 2.0 * n_params

    @staticmethod
    def calculate_bic(
        log_likelihood: float, n_params: int, n_obs: int
    ) -> float:
        return -2.0 * log_likelihood + n_params * np.log(n_obs)

    # -----------------------------------------------------------------------
    # GMM fitting
    # -----------------------------------------------------------------------

    def fit_gmm(
        self,
        X: np.ndarray,
        n_components: int,
        covariance_type: str,
        random_state: int,
    ) -> Optional[GaussianMixture]:
        model = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            max_iter=self.cfg.max_iter,
            random_state=random_state,
            init_params="k-means++",
        )

        try:
            model.fit(X)

            # Validate model
            if not np.all(np.isfinite(model.means_)):
                return None
            if not np.all(np.isfinite(model.covariances_)):
                return None
            if not np.all(np.isfinite(model.weights_)):
                return None
            if not np.allclose(np.sum(model.weights_), 1.0, atol=1e-6):
                return None
            if not np.isfinite(model.score(X)):
                return None

            # Degeneracy check: effectively empty components indicate a
            # collapsed (spike) solution and are rejected.
            min_weight = float(np.min(model.weights_))
            if min_weight < self.cfg.min_component_weight:
                print(
                    f"    Fit rejected (degenerate): components={n_components}, "
                    f"cov={covariance_type}, seed={random_state}: "
                    f"min weight={min_weight:.6f} < {self.cfg.min_component_weight}"
                )
                return None

            return model

        except Exception as exc:
            print(
                f"    Fit failed: components={n_components}, "
                f"cov={covariance_type}, seed={random_state}: {exc}"
            )
            return None

    # -----------------------------------------------------------------------
    # Component characterization
    # -----------------------------------------------------------------------

    def characterize_components(
        self,
        model: GaussianMixture,
        train_scaled: Dict[str, np.ndarray],
        train_data: Dict[str, pd.DataFrame],
        feature_means: Dict[str, float],
        feature_stds: Dict[str, float],
    ) -> pd.DataFrame:
        """Characterize GMM components using training data."""
        print("\n" + "=" * 80)
        print("COMPONENT CHARACTERIZATION")
        print("=" * 80)

        # Pool all training data
        X_train = np.vstack([train_scaled[asset] for asset in self.assets])

        # Get posterior responsibilities
        responsibilities = model.predict_proba(X_train)

        component_stats = []

        for k in range(model.n_components):
            weights = responsibilities[:, k]
            weight_sum = np.sum(weights)

            if weight_sum < 1e-10:
                continue

            # Normalize weights
            weights_norm = weights / weight_sum

            # Component occupancy
            occupancy = weight_sum / len(X_train)

            # Component mean (weighted average of observations)
            weighted_mean = np.average(X_train, axis=0, weights=weights_norm)

            # Component covariance (weighted)
            # Center the data
            centered = X_train - weighted_mean
            # Calculate weighted covariance
            weighted_cov = (centered * weights_norm[:, np.newaxis]).T @ centered

            # Convert to original scale
            # For log_return (feature 0)
            log_return_mean_orig = weighted_mean[0] * feature_stds['log_return'] + feature_means['log_return']
            log_return_std_orig = np.sqrt(weighted_cov[0, 0]) * feature_stds['log_return']

            # For other features
            range_pct_mean_orig = weighted_mean[1] * feature_stds['range_pct'] + feature_means['range_pct']
            vol_change_mean_orig = weighted_mean[2] * feature_stds['vol_change'] + feature_means['vol_change']
            rolling_vol_mean_orig = weighted_mean[3] * feature_stds['rolling_vol'] + feature_means['rolling_vol']

            # Component mixing weight
            mixing_weight = model.weights_[k]

            component_stats.append({
                'component': k,
                'mixing_weight': mixing_weight,
                'occupancy': occupancy,
                'mean_log_return': log_return_mean_orig,
                'std_log_return': log_return_std_orig,
                'mean_range_pct': range_pct_mean_orig,
                'mean_vol_change': vol_change_mean_orig,
                'mean_rolling_vol': rolling_vol_mean_orig,
                'covariance_matrix': weighted_cov.tolist(),
            })

        component_df = pd.DataFrame(component_stats)

        # Sort by mean log return (most positive first)
        component_df = component_df.sort_values('mean_log_return', ascending=False)

        print(f"\nComponent characteristics (sorted by mean log return):")
        print(component_df[['component', 'mixing_weight', 'occupancy', 'mean_log_return', 'std_log_return']].to_string(index=False))

        # Save component statistics
        component_df.to_csv(self.result_dir / "gmm_component_statistics.csv", index=False)

        return component_df

    @staticmethod
    def segment_break_mask(index: pd.DatetimeIndex, granularity: int) -> np.ndarray:
        """Return a boolean mask marking segment starts.

        A new segment starts at the first observation of each asset and at any
        gap larger than 1.5x the candle granularity (missing hours). Runs and
        transitions must never cross these boundaries.
        """
        mask = np.ones(len(index), dtype=bool)
        if len(index) > 1:
            diffs = pd.Series(index).diff()
            mask[1:] = (
                diffs.iloc[1:] > pd.Timedelta(seconds=granularity * 1.5)
            ).to_numpy()
        return mask

    @staticmethod
    def run_durations(
        assignments: np.ndarray, break_mask: np.ndarray, n_components: int
    ) -> Dict[int, List[int]]:
        """Consecutive-run lengths per component within segments."""
        durations: Dict[int, List[int]] = {k: [] for k in range(n_components)}
        current_component = None
        current_duration = 0

        for i, comp in enumerate(assignments):
            if break_mask[i] or comp != current_component:
                if current_component is not None:
                    durations[current_component].append(current_duration)
                current_component = comp
                current_duration = 1
            else:
                current_duration += 1

        if current_component is not None:
            durations[current_component].append(current_duration)

        return durations

    def calculate_empirical_persistence(
        self,
        durations: Dict[int, List[int]],
        n_components: int,
    ) -> Dict[int, Dict[str, float]]:
        """Summarize pooled run durations collected per asset/segment."""
        persistence_stats = {}

        for component in range(n_components):
            durations_list = durations.get(component, [])
            if durations_list:
                persistence_stats[component] = {
                    'mean_duration': float(np.mean(durations_list)),
                    'median_duration': float(np.median(durations_list)),
                    'std_duration': float(np.std(durations_list)),
                    'min_duration': int(np.min(durations_list)),
                    'max_duration': int(np.max(durations_list)),
                    'total_occurrences': len(durations_list),
                }
            else:
                persistence_stats[component] = {
                    'mean_duration': float('nan'),
                    'median_duration': float('nan'),
                    'std_duration': float('nan'),
                    'min_duration': 0,
                    'max_duration': 0,
                    'total_occurrences': 0,
                }

        return persistence_stats

    # -----------------------------------------------------------------------
    # GMM-based forecasting (supplementary)
    # -----------------------------------------------------------------------

    def estimate_component_returns(
        self,
        model: GaussianMixture,
        train_scaled: Dict[str, np.ndarray],
        train_data: Dict[str, pd.DataFrame],
        feature_means: Dict[str, float],
        feature_stds: Dict[str, float],
    ) -> np.ndarray:
        """
        Estimate component-specific expected next returns from training data.

        For each component k, calculate:
        μ̂⁺_k = Σ(τ_{a,t,k} * r̃_{a,t+1}) / Σ(τ_{a,t,k})

        where r̃_{a,t+1} is the standardized next-period log return.
        """
        n_components = model.n_components
        component_returns = np.zeros(n_components)

        for asset in self.assets:
            X = train_scaled[asset]
            df = train_data[asset]

            if len(X) < 2:
                continue

            # Get posterior component probabilities for all observations
            responsibilities = model.predict_proba(X)

            # Get standardized next returns
            # Use the original (unstandardized) log returns for the next period
            next_returns = df["log_return"].shift(-1).dropna().to_numpy()

            # Align with valid pairs (t, t+1)
            n_pairs = min(len(responsibilities), len(next_returns))
            if n_pairs < 2:
                continue

            # Standardize next returns
            next_returns_std = (next_returns[:n_pairs] - feature_means['log_return']) / feature_stds['log_return']

            # Calculate responsibility-weighted expected next return for each component
            for k in range(n_components):
                weights = responsibilities[:n_pairs, k]
                weighted_returns = weights * next_returns_std
                weight_sum = np.sum(weights)

                if weight_sum > 1e-10:
                    component_returns[k] += np.sum(weighted_returns) / weight_sum
                else:
                    component_returns[k] += 0.0

        # Average across assets
        component_returns /= len(self.assets)

        return component_returns

    def generate_gmm_forecasts(
        self,
        model: GaussianMixture,
        component_returns: np.ndarray,
        sequence: np.ndarray,
        feature_means: Dict[str, float],
        feature_stds: Dict[str, float],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate one-step-ahead forecasts using GMM component membership.

        r̂_{t+1|t} = Σ_k τ_{t,k} * μ̂⁺_k
        """
        if len(sequence) < 2:
            return np.array([]), np.array([])

        # Get posterior component probabilities
        responsibilities = model.predict_proba(sequence[:-1])

        # Component-conditioned expected returns (standardized scale)
        predicted_std = responsibilities @ component_returns

        # Transform back to original return scale
        predicted = (
            predicted_std * feature_stds['log_return']
            + feature_means['log_return']
        )

        # Actual returns (from standardized features, feature 0 is log_return)
        actual_std = sequence[1:, 0]
        actual = (
            actual_std * feature_stds['log_return']
            + feature_means['log_return']
        )

        return predicted, actual

    def evaluate_sequence(
        self,
        model: GaussianMixture,
        component_returns: np.ndarray,
        sequence: np.ndarray,
        feature_means: Dict[str, float],
        feature_stds: Dict[str, float],
    ) -> pd.DataFrame:
        """Evaluate a sequence and return predictions."""
        predicted, actual = self.generate_gmm_forecasts(
            model, component_returns, sequence, feature_means, feature_stds
        )

        df = pd.DataFrame({
            "predicted_return": predicted,
            "actual_return": actual,
        })
        return df

    # -----------------------------------------------------------------------
    # GMM model selection
    # -----------------------------------------------------------------------

    def select_gmm_model(
        self,
        train_scaled: Dict[str, np.ndarray],
        train_data: Dict[str, pd.DataFrame],
        feature_means: Dict[str, float],
        feature_stds: Dict[str, float],
    ) -> Tuple[GaussianMixture, pd.DataFrame]:
        print("\n" + "=" * 80)
        print("GMM MODEL SELECTION")
        print("=" * 80)
        print(f"\nSearch space:")
        print(f"  Components: {self.cfg.n_components_range}")
        print(f"  Covariance types: {self.cfg.covariance_types}")
        print(f"  Restarts per configuration: {self.cfg.n_restarts}")
        print(f"  Total configurations: {len(self.cfg.n_components_range) * len(self.cfg.covariance_types)}")
        print(f"  Total model fits: {len(self.cfg.n_components_range) * len(self.cfg.covariance_types) * self.cfg.n_restarts}")

        # Prepare pooled training data
        X_train = np.vstack([train_scaled[asset] for asset in self.assets])
        n_obs = len(X_train)

        print(f"\nPooled training observations: {n_obs}")

        rows = []
        best_model = None
        best_bic = float("inf")
        best_config = None

        for n_components in self.cfg.n_components_range:
            for cov_type in self.cfg.covariance_types:
                print(f"\n  Components={n_components}, Cov={cov_type}...")

                best_for_config = None

                for restart in range(self.cfg.n_restarts):
                    seed = self.cfg.random_seed + restart

                    model = self.fit_gmm(
                        X_train,
                        n_components,
                        cov_type,
                        seed,
                    )

                    if model is None:
                        continue

                    # sklearn's score() returns the MEAN log-likelihood per
                    # observation; information criteria require the TOTAL.
                    train_ll_mean = model.score(X_train)
                    train_ll_total = train_ll_mean * n_obs
                    n_params = self.estimate_n_params(model)

                    aic = self.calculate_aic(train_ll_total, n_params)
                    bic = self.calculate_bic(train_ll_total, n_params, n_obs)

                    row = {
                        "n_components": n_components,
                        "covariance_type": cov_type,
                        "restart": restart,
                        "random_state": seed,
                        "train_mean_log_likelihood": train_ll_mean,
                        "train_log_likelihood": train_ll_total,
                        "n_parameters": n_params,
                        "min_component_weight": float(np.min(model.weights_)),
                        "AIC": aic,
                        "BIC": bic,
                        "converged": model.converged_,
                        "iterations": model.n_iter_,
                    }

                    rows.append(row)

                    if (
                        best_for_config is None
                        or bic < best_for_config["BIC"]
                    ):
                        best_for_config = row

                    if bic < best_bic:
                        best_bic = bic
                        best_model = model
                        best_config = (n_components, cov_type)

                if best_for_config is not None:
                    print(
                        f"  Best restart: {best_for_config['restart']} | "
                        f"BIC={best_for_config['BIC']:.3f}"
                    )

        all_results = pd.DataFrame(rows)

        if all_results.empty:
            raise RuntimeError("All GMM fits failed")

        all_results.to_csv(
            self.result_dir / "gmm_model_selection_all_restarts.csv",
            index=False,
        )

        # Summary: best restart for each configuration
        summary = (
            all_results
            .sort_values(["BIC"])
            .groupby(["n_components", "covariance_type"], as_index=False)
            .first()
            .sort_values(["BIC"])
            .reset_index(drop=True)
        )

        summary.to_csv(
            self.result_dir / "gmm_model_selection_summary.csv",
            index=False,
        )

        if best_model is None:
            raise RuntimeError("No valid GMM model found")

        # Cross-check our BIC against scikit-learn's own bic(X) implementation
        sklearn_bic = best_model.bic(X_train)
        print(f"\nBIC verification: ours={best_bic:.3f}, sklearn bic(X)={sklearn_bic:.3f}")

        selected = {
            "n_components": int(best_config[0]),
            "covariance_type": str(best_config[1]),
            "selection_criterion": "minimum training-set BIC within predefined GMM candidate set",
        }

        print(f"\n{'=' * 80}")
        print("GMM SELECTION COMPLETE")
        print(f"{'=' * 80}")
        print(f"Best configuration: {best_config[0]} components, {best_config[1]} covariance")
        print(f"Best BIC: {best_bic:.3f}")
        print(f"Results saved to: {self.result_dir}")

        return best_model, all_results

    # -----------------------------------------------------------------------
    # Final refit
    # -----------------------------------------------------------------------

    def refit_final_model(
        self,
        train_scaled: Dict[str, np.ndarray],
        val_scaled: Dict[str, np.ndarray],
        ranked_configs: List[Tuple[int, str]],
    ) -> Tuple[GaussianMixture, Tuple[int, str]]:
        print("\n" + "=" * 80)
        print("REFITTING SELECTED GMM ON TRAIN + VALIDATION")
        print("=" * 80)

        # Pool train + validation
        X_train_val = np.vstack([
            train_scaled[asset] for asset in self.assets
        ] + [
            val_scaled[asset] for asset in self.assets
        ])

        print(f"\nPooled train+validation observations: {len(X_train_val)}")
        print(f"Candidate configurations (train-BIC order): {ranked_configs}")

        # Predefined fallback rule: walk down the train-BIC ranking and use
        # the first configuration that produces a non-degenerate fit on
        # train+validation. A configuration whose every restart collapses to
        # an effectively empty component is numerically unstable and cannot
        # serve as the final model.
        n_obs = len(X_train_val)
        used_config = None
        final_model = None
        best_bic = None
        best_seed = None
        n_valid_candidates = 0
        refit_rows = []

        for n_components, cov_type in ranked_configs:
            candidates = []
            for i in range(self.cfg.n_restarts):
                seed = self.cfg.random_seed + i

                # Fit without the degeneracy rejection so that every
                # attempt's statistics (including collapsed fits) are
                # recorded for auditability.
                model = GaussianMixture(
                    n_components=n_components,
                    covariance_type=cov_type,
                    max_iter=self.cfg.max_iter,
                    random_state=seed,
                    init_params="k-means++",
                )
                try:
                    model.fit(X_train_val)
                except Exception:
                    refit_rows.append({
                        "n_components": n_components,
                        "covariance_type": cov_type,
                        "restart": i,
                        "random_state": seed,
                        "train_val_log_likelihood": np.nan,
                        "n_parameters": np.nan,
                        "min_component_weight": np.nan,
                        "degenerate": True,
                        "BIC": np.nan,
                        "converged": False,
                        "iterations": np.nan,
                        "fit_error": True,
                    })
                    continue

                ll_total = model.score(X_train_val) * n_obs
                n_params = self.estimate_n_params(model)
                bic = self.calculate_bic(ll_total, n_params, n_obs)
                min_weight = float(np.min(model.weights_))
                degenerate = min_weight < self.cfg.min_component_weight

                refit_rows.append({
                    "n_components": n_components,
                    "covariance_type": cov_type,
                    "restart": i,
                    "random_state": seed,
                    "train_val_log_likelihood": ll_total,
                    "n_parameters": n_params,
                    "min_component_weight": min_weight,
                    "degenerate": degenerate,
                    "BIC": bic,
                    "converged": bool(model.converged_),
                    "iterations": int(model.n_iter_),
                    "fit_error": False,
                })

                if degenerate:
                    continue
                candidates.append((bic, seed, model))

            if not candidates:
                print(
                    f"  {n_components} components / {cov_type}: all refits "
                    f"degenerate, skipping"
                )
                continue

            candidates.sort(key=lambda t: t[0])
            bic, seed, model = candidates[0]
            print(
                f"  {n_components} components / {cov_type}: "
                f"{len(candidates)} valid refits, best BIC={bic:.3f} "
                f"(seed={seed})"
            )

            if final_model is None:
                used_config = (n_components, cov_type)
                final_model = model
                best_bic = bic
                best_seed = seed
                n_valid_candidates = len(candidates)
                break

        if final_model is None:
            raise RuntimeError(
                "Every candidate configuration produced only degenerate "
                "fits on train+validation data"
            )

        if used_config != tuple(ranked_configs[0]):
            print(
                f"\nNOTE: train-BIC-optimal configuration {ranked_configs[0]} "
                f"was degenerate on refit; using {used_config} instead."
            )

        print(f"\nFinal model: {used_config[0]} components, {used_config[1]} covariance")
        print(f"Refit seed: {best_seed} (of {n_valid_candidates} valid candidates)")
        print(f"Refit BIC: {best_bic:.3f}")
        print(f"Refit converged: {final_model.converged_}")
        print(f"Refit iterations: {final_model.n_iter_}")
        print(f"Min component weight: {float(np.min(final_model.weights_)):.6f}")

        # Save every refit attempt (including degenerate fits) so the
        # rejection decisions are auditable.
        if refit_rows:
            pd.DataFrame(refit_rows).to_csv(
                self.result_dir / "gmm_refit_candidate_stats.csv",
                index=False,
            )
            print(
                f"Refit candidate stats saved to: "
                f"{self.result_dir / 'gmm_refit_candidate_stats.csv'}"
            )

        return final_model, used_config

    # -----------------------------------------------------------------------
    # Test evaluation (supplementary forecasting)
    # -----------------------------------------------------------------------

    def evaluate_test_set(
        self,
        final_model: GaussianMixture,
        train_scaled: Dict[str, np.ndarray],
        val_scaled: Dict[str, np.ndarray],
        test_scaled: Dict[str, np.ndarray],
        train_data: Dict[str, pd.DataFrame],
        val_data: Dict[str, pd.DataFrame],
        feature_means: Dict[str, float],
        feature_stds: Dict[str, float],
    ) -> Dict[str, pd.DataFrame]:
        print("\n" + "=" * 80)
        print("TEST SET EVALUATION (SUPPLEMENTARY FORECASTING)")
        print("=" * 80)

        # Estimate component returns using train + validation data
        train_val_scaled = {
            asset: np.vstack([train_scaled[asset], val_scaled[asset]])
            for asset in self.assets
        }
        train_val_data = {
            asset: pd.concat([train_data[asset], val_data[asset]])
            for asset in self.assets
        }

        component_returns = self.estimate_component_returns(
            final_model, train_val_scaled, train_val_data, feature_means, feature_stds
        )

        print(f"\nComponent-conditioned expected returns (standardized):")
        for k in range(final_model.n_components):
            print(f"  Component {k}: {component_returns[k]:.6f}")

        test_results = {}

        for asset in self.assets:
            pred_df = self.evaluate_sequence(
                final_model,
                component_returns,
                test_scaled[asset],
                feature_means,
                feature_stds,
            )

            test_results[asset] = pred_df

            # Calculate metrics
            predictions = pred_df["predicted_return"].to_numpy()
            actuals = pred_df["actual_return"].to_numpy()

            rmse = np.sqrt(mean_squared_error(actuals, predictions))
            mae = mean_absolute_error(actuals, predictions)

            # Directional accuracy
            pred_sign = np.sign(predictions)
            actual_sign = np.sign(actuals)
            directional_acc = np.mean(pred_sign == actual_sign)

            print(f"\n{asset}:")
            print(f"  Test observations: {len(pred_df)}")
            print(f"  RMSE: {rmse:.8f}")
            print(f"  MAE: {mae:.8f}")
            print(f"  Directional accuracy: {directional_acc:.4f}")

        return test_results

    # -----------------------------------------------------------------------
    # Component analysis (PRIMARY)
    # -----------------------------------------------------------------------

    def analyze_components(
        self,
        model: GaussianMixture,
        train_scaled: Dict[str, np.ndarray],
        val_scaled: Dict[str, np.ndarray],
        test_scaled: Dict[str, np.ndarray],
        train_data: Dict[str, pd.DataFrame],
        val_data: Dict[str, pd.DataFrame],
        test_data: Dict[str, pd.DataFrame],
        feature_means: Dict[str, float],
        feature_stds: Dict[str, float],
    ) -> Dict[str, pd.DataFrame]:
        print("\n" + "=" * 80)
        print("COMPONENT ANALYSIS (PRIMARY)")
        print("=" * 80)

        # Characterize components
        component_stats = self.characterize_components(
            model, train_scaled, train_data, feature_means, feature_stds
        )

        # Calculate empirical persistence and transitions for each split.
        # Runs and transitions are computed PER ASSET and reset at asset
        # boundaries and at gaps larger than 1.5x the candle granularity,
        # so no run or transition ever spans unrelated observations.
        n_components = model.n_components
        component_data = {}

        for split_name, scaled_dict, data_dict in [
            ("train", train_scaled, train_data),
            ("validation", val_scaled, val_data),
            ("test", test_scaled, test_data),
        ]:
            pooled_durations: Dict[int, List[int]] = {
                k: [] for k in range(n_components)
            }
            transition_counts = np.zeros((n_components, n_components))
            all_assignments = []
            assignment_records = []

            for asset in self.assets:
                responsibilities = model.predict_proba(scaled_dict[asset])
                assignments = np.argmax(responsibilities, axis=1)
                all_assignments.append(assignments)

                index = data_dict[asset].index
                break_mask = self.segment_break_mask(index, self.cfg.granularity)

                durations = self.run_durations(assignments, break_mask, n_components)
                for k in range(n_components):
                    pooled_durations[k].extend(durations[k])

                for i in range(1, len(assignments)):
                    if not break_mask[i]:
                        transition_counts[assignments[i - 1], assignments[i]] += 1

                for ts, comp in zip(index, assignments):
                    assignment_records.append(
                        {"timestamp": ts, "asset": asset, "component": int(comp)}
                    )

            component_assignments = np.concatenate(all_assignments)

            # Component distribution
            component_counts = np.bincount(component_assignments, minlength=n_components)
            component_dist = component_counts / len(component_assignments)

            print(f"\n{split_name.upper()} component distribution:")
            for k in range(n_components):
                print(f"  Component {k}: {component_dist[k]:.4f}")

            # Persistence statistics from pooled per-segment durations
            persistence = self.calculate_empirical_persistence(
                pooled_durations, n_components
            )
            persistence_df = pd.DataFrame.from_dict(persistence, orient='index')
            persistence_df.index.name = 'component'
            persistence_df.to_csv(self.result_dir / f"gmm_{split_name}_persistence.csv")

            # Empirical transition frequencies (excludes boundary/gap pairs)
            row_sums = transition_counts.sum(axis=1, keepdims=True)
            transition_freqs = transition_counts / np.maximum(row_sums, 1)
            transitions_df = pd.DataFrame(
                transition_freqs,
                index=[f"Component {i}" for i in range(n_components)],
                columns=[f"Component {i}" for i in range(n_components)],
            )
            transitions_df.to_csv(self.result_dir / f"gmm_{split_name}_empirical_transitions.csv")

            # Per-observation assignments with asset/timestamp for auditability
            pd.DataFrame(assignment_records).to_csv(
                self.result_dir / f"gmm_{split_name}_assignments.csv", index=False
            )

            component_data[split_name] = {
                'persistence': persistence,
                'transitions': transition_freqs,
                'distribution': component_dist,
                'assignments': component_assignments,
            }

        # Save component weights
        weights_df = pd.DataFrame(
            {
                "component": range(model.n_components),
                "weight": model.weights_,
            }
        )
        weights_df.to_csv(self.result_dir / "gmm_component_weights.csv", index=False)

        # Save component means (in standardized space)
        means_df = pd.DataFrame(
            model.means_,
            columns=self.FEATURE_COLS,
            index=[f"Component {i}" for i in range(model.n_components)],
        )
        means_df.to_csv(self.result_dir / "gmm_component_means_standardized.csv")

        return component_data

    # -----------------------------------------------------------------------
    # Trading backtest (regime-based, same as HMM)
    # -----------------------------------------------------------------------

    def run_trading_backtest(
        self,
        final_model: GaussianMixture,
        test_scaled: Dict[str, np.ndarray],
        test_data: Dict[str, pd.DataFrame],
        feature_stds: Dict[str, float],
    ) -> Optional[pd.DataFrame]:
        """Run trading backtest using GMM component assignments."""
        print("\n" + "=" * 80)
        print("TRADING BACKTEST (GMM)")
        print("=" * 80)

        trading_dir = self.output_dir / "trading"
        trading_dir.mkdir(parents=True, exist_ok=True)

        try:
            all_rows = []
            summaries = []

            for asset in self.assets:
                # Get component assignments for test set
                responsibilities = final_model.predict_proba(test_scaled[asset])
                component_assignments = np.argmax(responsibilities, axis=1)

                # Get test data
                df = test_data[asset].copy()
                df["component"] = component_assignments

                # Map components to positions based on mean log return.
                # Components with positive mean log return (standardized
                # space) are mapped to LONG; all others to FLAT. This is a
                # trading rule, not a regime label: the component names in
                # the thesis refer to volatility characteristics.
                component_means = final_model.means_[:, 0]  # log_return feature
                long_components = [i for i, mean in enumerate(component_means) if mean > 0]

                df["position"] = df["component"].apply(
                    lambda x: 1.0 if x in long_components else 0.0
                )

                # ENFORCE SIGNAL LAG: Use t-1 component for t position
                df["position"] = df["position"].shift(1).fillna(0.0)

                # ENFORCE MINIMUM HOLDING PERIOD
                min_hold = self.cfg.min_holding_periods
                if min_hold > 0:
                    df["last_trade_idx"] = None
                    df["effective_position"] = df["position"].copy()

                    for i in range(1, len(df)):
                        if df["position"].iloc[i] != df["position"].iloc[i-1]:
                            df["last_trade_idx"].iloc[i] = i
                        else:
                            df["last_trade_idx"].iloc[i] = df["last_trade_idx"].iloc[i-1]

                    df["last_trade_idx"].iloc[0] = 0

                    for i in range(1, len(df)):
                        if df["last_trade_idx"].iloc[i] is not None:
                            periods_since_trade = i - df["last_trade_idx"].iloc[i]
                            if periods_since_trade < min_hold:
                                df["effective_position"].iloc[i] = df["effective_position"].iloc[i-1]

                    df["position"] = df["effective_position"]
                    df = df.drop(columns=["last_trade_idx", "effective_position"], errors="ignore")

                # Calculate returns
                df["asset_simple_return"] = np.expm1(df["log_return"])
                df["strategy_return"] = df["position"] * df["asset_simple_return"]

                # Calculate buy & hold return
                df["buy_hold_return"] = df["asset_simple_return"]

                # Calculate transaction costs
                transaction_cost = self.cfg.transaction_fee_bps + self.cfg.slippage_bps
                df["transaction_cost"] = df["position"].diff().abs() * (transaction_cost / 10000.0)

                # Calculate net returns
                df["strategy_net_return"] = df["strategy_return"] - df["transaction_cost"]
                df["buy_hold_net_return"] = df["buy_hold_return"]

                # Calculate cumulative returns
                df["strategy_cumulative"] = (1 + df["strategy_net_return"]).cumprod() - 1
                df["buy_hold_cumulative"] = (1 + df["buy_hold_net_return"]).cumprod() - 1

                # Calculate metrics
                total_return = df["strategy_cumulative"].iloc[-1] * 100
                buy_hold_return = df["buy_hold_cumulative"].iloc[-1] * 100
                excess_return = total_return - buy_hold_return

                # Count trades
                trades = df["position"].diff().abs().sum()

                # Exposure
                exposure = df["position"].mean() * 100

                # Transaction costs
                total_costs = df["transaction_cost"].sum() * 100

                # Risk metrics (same convention as HMM experiments:
                # hourly returns annualized with sqrt(8760))
                hours_per_year = 8760

                def sharpe_ratio(returns: pd.Series) -> float:
                    std = float(returns.std(ddof=1))
                    if std <= 0 or not np.isfinite(std):
                        return float("nan")
                    return float(
                        returns.mean() / std * np.sqrt(hours_per_year)
                    )

                strategy_sharpe = sharpe_ratio(df["strategy_net_return"])
                buy_hold_sharpe = sharpe_ratio(df["buy_hold_net_return"])

                summary = {
                    "asset": asset,
                    "strategy_total_return_pct": float(total_return),
                    "buy_hold_total_return_pct": float(buy_hold_return),
                    "excess_return_pct": float(excess_return),
                    "strategy_sharpe": strategy_sharpe,
                    "buy_hold_sharpe": buy_hold_sharpe,
                    "trades": int(trades),
                    "exposure_pct": float(exposure),
                    "transaction_cost_total_pct": float(total_costs),
                }

                summaries.append(summary)
                all_rows.append(df)

                print(f"\n{asset}:")
                print(f"  Strategy return: {total_return:.2f}%")
                print(f"  Buy & hold return: {buy_hold_return:.2f}%")
                print(f"  Excess return: {excess_return:.2f}%")
                print(f"  Strategy Sharpe: {strategy_sharpe:.4f}")
                print(f"  Buy & hold Sharpe: {buy_hold_sharpe:.4f}")
                print(f"  Trades: {trades}")
                print(f"  Exposure: {exposure:.2f}%")
                print(f"  Transaction costs: {total_costs:.2f}%")

            if summaries:
                summary_df = pd.DataFrame(summaries)
                summary_df.to_csv(trading_dir / "gmm_trading_performance_summary.csv", index=False)

                all_backtests = pd.concat(all_rows, ignore_index=True)
                all_backtests.to_csv(trading_dir / "gmm_all_assets_trading_backtest.csv", index=False)

                # Save config
                config = {
                    "strategy": "GMM component-based (positive-mean-return components=LONG, others=FLAT)",
                    "transaction_fee_bps": self.cfg.transaction_fee_bps,
                    "slippage_bps": self.cfg.slippage_bps,
                    "min_holding_periods": self.cfg.min_holding_periods,
                    "long_components": long_components,
                }

                with open(trading_dir / "gmm_trading_config.json", "w") as f:
                    json.dump(config, f, indent=2)

                print(f"\n✅ GMM trading backtest results saved to: {trading_dir}")
                print(summary_df.to_string(index=False))

                return summary_df

        except Exception as e:
            print(f"⚠️ GMM trading backtest failed: {e}")
            return None

    # -----------------------------------------------------------------------
    # Main experiment flow
    # -----------------------------------------------------------------------

    def run(self):
        print("\n" + "=" * 80)
        print("STANDARD GMM HOURLY EXPERIMENT")
        print("=" * 80)
        print(f"\nConfiguration:")
        print(f"  Assets: {self.cfg.assets}")
        print(f"  Period: {self.cfg.start_date} to {self.cfg.end_date}")
        print(f"  Components: {self.cfg.n_components_range}")
        print(f"  Covariance types: {self.cfg.covariance_types}")
        print(f"  Restarts: {self.cfg.n_restarts}")
        print(f"  Max EM iterations: {self.cfg.max_iter}")
        print(f"\nPrimary focus: Regime identification")
        print(f"Supplementary: GMM-based forecasting")

        # 1. Load data
        asset_data = self.load_data()

        # 2. Split data
        train_data, val_data, test_data = self.split_data(asset_data)

        # 3. Fit standardizer (all features)
        feature_means, feature_stds = self.fit_standardizer(train_data)

        # 4. Standardize
        train_scaled = {
            asset: self.standardize_sequence(df, feature_means, feature_stds)
            for asset, df in train_data.items()
        }
        val_scaled = {
            asset: self.standardize_sequence(df, feature_means, feature_stds)
            for asset, df in val_data.items()
        }
        test_scaled = {
            asset: self.standardize_sequence(df, feature_means, feature_stds)
            for asset, df in test_data.items()
        }

        # 5. GMM model selection
        selected_model, all_results = self.select_gmm_model(
            train_scaled,
            train_data,
            feature_means,
            feature_stds,
        )

        # 6. Save selected model info
        selected_info = {
            "n_components": int(selected_model.n_components),
            "covariance_type": str(selected_model.covariance_type),
            "n_restarts": int(self.cfg.n_restarts),
            "selection_criterion": "minimum training-set BIC within predefined GMM candidate set",
            "converged": bool(selected_model.converged_),
            "iterations": int(selected_model.n_iter_),
        }

        # Rank all configurations by their best valid-restart train BIC.
        # Configurations with no non-degenerate restart are ineligible.
        config_summary = (
            all_results
            .sort_values(["BIC"])
            .groupby(["n_components", "covariance_type"], as_index=False)
            .first()
            .sort_values(["BIC"])
        )
        ranked_configs = [
            (int(row.n_components), str(row.covariance_type))
            for row in config_summary.itertuples()
        ]

        with open(self.result_dir / "selected_gmm_model.json", "w") as f:
            json.dump(selected_info, f, indent=2)

        # 7. Final refit on train + validation. If the BIC-optimal
        # configuration degenerates on refit, the predefined fallback rule
        # selects the next-ranked stable configuration.
        final_model, used_config = self.refit_final_model(
            train_scaled,
            val_scaled,
            ranked_configs,
        )

        # Record the configuration actually used for all downstream results
        selected_info["final_n_components"] = int(used_config[0])
        selected_info["final_covariance_type"] = str(used_config[1])
        selected_info["final_model_note"] = (
            "final refit configuration; may differ from train-BIC selection "
            "if the selected configuration produced only degenerate fits"
        )
        with open(self.result_dir / "selected_gmm_model.json", "w") as f:
            json.dump(selected_info, f, indent=2)

        # 8. Component analysis (PRIMARY)
        component_data = self.analyze_components(
            final_model,
            train_scaled,
            val_scaled,
            test_scaled,
            train_data,
            val_data,
            test_data,
            feature_means,
            feature_stds,
        )

        # 9. Test evaluation (SUPPLEMENTARY forecasting)
        test_results = self.evaluate_test_set(
            final_model,
            train_scaled,
            val_scaled,
            test_scaled,
            train_data,
            val_data,
            feature_means,
            feature_stds,
        )

        # 10. Save test forecasts
        for asset, pred_df in test_results.items():
            pred_df.to_csv(
                self.forecast_dir / f"{asset}_test_forecasts.csv",
                index=False,
            )

        # 11. Trading backtest (regime-based, same as HMM)
        if self.cfg.enable_trading_backtest:
            self.run_trading_backtest(final_model, test_scaled, test_data, feature_stds)

        print("\n" + "=" * 80)
        print("GMM EXPERIMENT COMPLETE")
        print("=" * 80)
        print(f"\nResults saved to: {self.output_dir}")


if __name__ == "__main__":
    config = GMMExperimentConfig()
    experiment = GMMThesisExperiment(config)
    experiment.run()
