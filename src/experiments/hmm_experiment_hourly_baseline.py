from __future__ import annotations

"""
BASELINE MASTER'S THESIS EXPERIMENT - HOURLY DATA
Fixed Configuration: 4-State Diagonal HMM for Cryptocurrency Regime Detection

Protocol
--------
- BTC-USD, ETH-USD, LTC-USD
- HOURLY candles (3600 second granularity)
- Global HMM fitted jointly to three independent sequences
- 60/20/20 chronological train/validation/test split
- FIXED configuration: 4 hidden states, diagonal covariance
- 5 random initializations (select lowest training-set BIC)
- Maximum EM iterations: 500
- Training-only standardisation
- Model selection: lowest training-set BIC among 5 restarts (NO hyperparameter search)
- Validation RMSE/MAE: out-of-sample forecasting diagnostics, not selection criteria
- AIC/BIC: training-set information criteria
- Final model: selected restart refitted on train + validation
- Test set: untouched until final evaluation
- Forecast: filtered probabilities -> transition matrix -> expected next return
- MAPE deliberately excluded for log-return targets
- DM test: HMM versus random-walk/no-change return benchmark
- State labels derived from training information only

BASELINE CONFIGURATION
----------------------
- Number of hidden states: 4 (FIXED)
- Covariance structure: diagonal (FIXED)
- Random initializations: 5
- Maximum EM iterations: 500
- Selection criterion: lowest training-set BIC among 5 restarts
- Data: Same pooled BTC, ETH, and LTC observations
- Features: Same four standardized OHLCV-derived features
- Training: Baum-Welch / EM

COMPARISON PURPOSE
------------------
This baseline provides a direct comparison with the optimized experiment:
- Baseline: Best of 5 restarts for fixed (4-state, diagonal) configuration
- Optimized: Best across 20 configurations (states 2-6 × 4 covariance types) × 5 restarts

The comparison tests whether searching across state counts and covariance structures
provides benefits beyond a fixed, theoretically motivated configuration.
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

# Suppress numerical warnings from matrix operations in HMM filtering
warnings.filterwarnings("ignore", message=".*overflow encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*divide by zero encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in matmul.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import mean_squared_error, mean_absolute_error
from joblib import Parallel, delayed
import matplotlib.pyplot as plt

from src.data_loader import fetch_coinbase_candles

# Suppress numpy matmul warnings during HMM operations
warnings.filterwarnings("ignore", message=".*divide by zero encountered in matmul")
warnings.filterwarnings("ignore", message=".*overflow encountered in matmul")
warnings.filterwarnings("ignore", message=".*invalid value encountered in matmul")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class BaselineHourlyConfig:
    assets: Tuple[str, ...] = ("BTC-USD", "ETH-USD", "LTC-USD")
    start_date: str = "2024-01-01T00:00:00Z"
    end_date: str = "2026-01-01T00:00:00Z"

    # FIXED baseline configuration
    n_states: int = 4  # FIXED
    covariance_type: str = "diag"  # FIXED
    n_restarts: int = 5
    n_iter: int = 500  # Maximum EM iterations
    tol: float = 1e-4
    random_seed: int = 20260910

    train_fraction: float = 0.60
    validation_fraction: float = 0.20

    rolling_vol_window: int = 24  # 24 hours = 1 day for hourly data
    granularity: int = 3600  # Hourly candles in seconds

    output_dir: str = "reports/hmm_experiment_hourly_baseline"
    
    # Trading backtest configuration (regime-based, same as daily experiment)
    enable_trading_backtest: bool = True
    transaction_fee_bps: float = 7.0  # Fee component
    slippage_bps: float = 3.0  # Slippage component
    signal_threshold: float = 0.0  # Not used in regime-based strategy
    min_holding_periods: int = 3  # Minimum holding period in hours


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

class BaselineHourlyExperiment:

    FEATURE_COLS = [
        "log_return",
        "range_pct",
        "vol_change",
        "rolling_vol",
    ]

    def __init__(self, config: BaselineHourlyConfig = BaselineHourlyConfig()):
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
        print("LOADING HOURLY DATA (BASELINE)")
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
        print("SPLITTING DATA (BASELINE)")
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
    ) -> Tuple[np.ndarray, np.ndarray]:
        print("\n" + "=" * 80)
        print("FITTING STANDARDIZER (BASELINE)")
        print("=" * 80)

        X = np.vstack([
            train_data[a][self.FEATURE_COLS].to_numpy(dtype=float)
            for a in self.assets
        ])

        mean = X.mean(axis=0)
        std = X.std(axis=0, ddof=0)

        if np.any(std <= 0) or np.any(~np.isfinite(std)):
            raise ValueError(
                f"Invalid training standard deviations: {std}"
            )

        params = pd.DataFrame({
            "feature": self.FEATURE_COLS,
            "training_mean": mean,
            "training_std": std,
        })
        params.to_csv(
            self.result_dir / "training_standardization_parameters.csv",
            index=False,
        )

        print("\nPer-feature training mean / std:")
        print(params.to_string(index=False))

        return mean, std

    def standardize_sequence(
        self,
        df: pd.DataFrame,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
    ) -> np.ndarray:
        df_std = df.copy()
        for i, col in enumerate(self.FEATURE_COLS):
            df_std[col] = (df_std[col] - feature_mean[i]) / feature_std[i]
        return df_std[self.FEATURE_COLS].to_numpy(dtype=float)

    # -----------------------------------------------------------------------
    # HMM parameter count / information criteria
    # -----------------------------------------------------------------------

    @staticmethod
    def covariance_parameter_count(
        n_states: int, n_features: int, covariance_type: str
    ) -> int:

        if covariance_type == "full":
            return n_states * n_features * (n_features + 1) // 2
        if covariance_type == "diag":
            return n_states * n_features
        if covariance_type == "tied":
            return n_features * (n_features + 1) // 2
        if covariance_type == "spherical":
            return n_states

        raise ValueError(f"Unknown covariance type: {covariance_type}")

    @classmethod
    def estimate_n_params(cls, model: GaussianHMM) -> int:
        n = model.n_components
        d = model.n_features

        return (
            (n - 1)
            + n * (n - 1)
            + n * d
            + cls.covariance_parameter_count(
                n, d, model.covariance_type
            )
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
    # Model fitting
    # -----------------------------------------------------------------------

    def fit_model(
        self,
        X: np.ndarray,
        lengths: List[int],
        n_states: int,
        covariance_type: str,
        random_state: int,
    ) -> Optional[GaussianHMM]:

        model = GaussianHMM(
            n_components=n_states,
            covariance_type=covariance_type,
            n_iter=self.cfg.n_iter,
            tol=self.cfg.tol,
            random_state=random_state,
            init_params="stmc",
        )

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(X, lengths=lengths)

            if not np.all(np.isfinite(model.means_)):
                return None

            if not np.all(np.isfinite(model.transmat_)):
                return None
            if not np.all(np.isfinite(model.startprob_)):
                return None
            if not np.allclose(np.sum(model.transmat_, axis=1), 1.0, atol=1e-6):
                return None
            if not np.isfinite(model.score(X, lengths=lengths)):
                return None

            return model

        except Exception as exc:
            print(
                f"    Fit failed: states={n_states}, "
                f"cov={covariance_type}, seed={random_state}: {exc}"
            )
            return None

    # -----------------------------------------------------------------------
    # Forward filtering
    # -----------------------------------------------------------------------

    def _filter_sequence(
        self,
        model: GaussianHMM,
        sequence: np.ndarray,
        initial_filtered: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Forward filtering to compute posterior state probabilities."""
        X = np.asarray(sequence, dtype=float)
        K = int(model.n_components)
        if X.ndim != 2 or X.shape[1] != model.n_features:
            raise ValueError(f"Expected sequence shape (T,{model.n_features}), got {X.shape}.")
        if len(X) == 0:
            return np.empty((0, K))

        A = np.asarray(model.transmat_, dtype=float)
        pi = np.asarray(model.startprob_, dtype=float).reshape(-1)
        if A.shape != (K, K) or pi.shape != (K,):
            raise ValueError("Invalid HMM transition/start probability shapes.")
        if not np.all(np.isfinite(A)) or not np.all(np.isfinite(pi)):
            raise ValueError("Non-finite HMM probabilities.")
        A = np.clip(A, 1e-300, None)
        A = A / A.sum(axis=1, keepdims=True)
        pi = np.clip(pi, 1e-300, None)
        pi = pi / pi.sum()

        log_emissions = self._log_gaussian_density(
            X, model.means_, model.covars_, model.covariance_type, model=model
        )
        if not np.all(np.isfinite(log_emissions)):
            raise ValueError("Non-finite emission log-likelihoods.")

        logA = np.log(A)
        alpha = np.empty((len(X), K), dtype=float)

        if initial_filtered is None:
            log_prior = np.log(pi)
        else:
            prior = np.asarray(initial_filtered, dtype=float).reshape(-1)
            if prior.shape != (K,) or not np.all(np.isfinite(prior)):
                raise ValueError("Invalid initial filtered state distribution.")
            prior = np.clip(prior, 1e-300, None)
            prior = prior / prior.sum()
            log_prior = logsumexp(np.log(prior)[:, None] + logA, axis=0)

        log_alpha = log_prior + log_emissions[0]
        log_alpha -= logsumexp(log_alpha)
        alpha[0] = np.exp(log_alpha)

        for t in range(1, len(X)):
            log_pred = logsumexp(log_alpha[:, None] + logA, axis=0)
            log_alpha = log_pred + log_emissions[t]
            log_alpha -= logsumexp(log_alpha)
            alpha[t] = np.exp(log_alpha)

        return alpha

    @staticmethod
    def _log_gaussian_density(
        X: np.ndarray,
        means: np.ndarray,
        covars: np.ndarray,
        covariance_type: str,
        model: Optional[GaussianHMM] = None,
    ) -> np.ndarray:
        """Return log emission densities in a version-safe way."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or not np.all(np.isfinite(X)):
            raise ValueError("X must be a finite 2-D array.")

        if model is not None and hasattr(model, "_compute_log_likelihood"):
            try:
                out = np.asarray(model._compute_log_likelihood(X), dtype=float)
                if out.shape == (len(X), model.n_components) and np.all(np.isfinite(out)):
                    return out
            except Exception:
                pass

        means = np.asarray(means, dtype=float)
        covars = np.asarray(covars, dtype=float)
        n_samples, n_features = X.shape
        n_states = means.shape[0]
        if means.shape != (n_states, n_features):
            raise ValueError(f"Invalid means shape {means.shape} for X shape {X.shape}.")

        out = np.empty((n_samples, n_states), dtype=float)
        eps = 1e-8
        for k in range(n_states):
            diff = X - means[k]
            if covariance_type == "full":
                cov = covars[k]
            elif covariance_type == "diag":
                if covars.ndim == 3:
                    cov = np.diag(np.diag(covars[k]))
                elif covars.ndim == 2 and covars.shape[1] == n_features:
                    cov = np.diag(covars[k])
                else:
                    cov = np.diag(covars[k])
            elif covariance_type == "tied":
                cov = covars
            elif covariance_type == "spherical":
                cov = covars[k] * np.eye(n_features)
            else:
                raise ValueError(f"Unknown covariance type: {covariance_type}")

            try:
                sign, logdet = np.linalg.slogdet(cov + eps * np.eye(n_features))
                if sign <= 0:
                    out[:, k] = -np.inf
                    continue
                inv_cov = np.linalg.inv(cov + eps * np.eye(n_features))
                quad = np.sum(diff @ inv_cov * diff, axis=1)
                out[:, k] = -0.5 * (n_features * np.log(2 * np.pi) + logdet + quad)
            except Exception:
                out[:, k] = -np.inf

        return out

    def _last_filtered_state(
        self, model: GaussianHMM, sequence: np.ndarray, initial_filtered: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Return the filtered state distribution at the final observation."""
        filtered = self._filter_sequence(model, sequence, initial_filtered=initial_filtered)
        return filtered[-1]

    @staticmethod
    def _return_scale_scalar(value: Any, name: str) -> float:
        """Extract feature-0 scaling parameter (log_return) as a scalar."""
        arr = np.asarray(value, dtype=float).reshape(-1)
        if arr.size == 0 or not np.isfinite(arr[0]):
            raise ValueError(f"{name} must contain a finite first-feature value.")
        return float(arr[0])

    def _one_step_forecasts_from_filtered(
        self,
        model: GaussianHMM,
        sequence: np.ndarray,
        filtered: np.ndarray,
        log_return_mean: float,
        log_return_std: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate one-step forecasts from filtered probabilities."""
        if len(sequence) < 2:
            return np.array([]), np.array([])

        next_probs = filtered[:-1] @ np.asarray(model.transmat_, dtype=float)
        state_means = np.asarray(model.means_, dtype=float)[:, 0]

        predicted_std = next_probs @ state_means
        predicted = (
            predicted_std * self._return_scale_scalar(log_return_std, "log_return_std")
            + self._return_scale_scalar(log_return_mean, "log_return_mean")
        )

        actual = (
            np.asarray(sequence[1:, 0], dtype=float)
            * self._return_scale_scalar(log_return_std, "log_return_std")
            + self._return_scale_scalar(log_return_mean, "log_return_mean")
        )

        return predicted, actual

    def evaluate_sequence(
        self,
        model: GaussianHMM,
        sequence: np.ndarray,
        log_return_mean: float,
        log_return_std: float,
        start_filtered: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        """Evaluate a sequence and return predictions."""
        filtered = self._filter_sequence(model, sequence, initial_filtered=start_filtered)
        predicted, actual = self._one_step_forecasts_from_filtered(
            model, sequence, filtered, log_return_mean, log_return_std
        )

        df = pd.DataFrame({
            "predicted_return": predicted,
            "actual_return": actual,
        })
        return df

    # -----------------------------------------------------------------------
    # Baseline model selection (fixed configuration, 5 restarts)
    # -----------------------------------------------------------------------

    def select_baseline_model(
        self,
        train_scaled: Dict[str, np.ndarray],
        val_scaled: Dict[str, np.ndarray],
        log_return_mean: float,
        log_return_std: float,
    ) -> Tuple[GaussianHMM, pd.DataFrame]:
        print("\n" + "=" * 80)
        print("BASELINE MODEL SELECTION (FIXED CONFIGURATION)")
        print("=" * 80)
        print(f"\nFixed configuration:")
        print(f"  Number of states: {self.cfg.n_states}")
        print(f"  Covariance type: {self.cfg.covariance_type}")
        print(f"  Random initializations: {self.cfg.n_restarts}")
        print(f"  Maximum EM iterations: {self.cfg.n_iter}")
        print(f"  Selection criterion: lowest training-set BIC among restarts")

        # Prepare pooled training data
        X_train = np.vstack([train_scaled[asset] for asset in self.assets])
        train_lengths = [len(train_scaled[asset]) for asset in self.assets]

        n_obs = len(X_train)
        self._training_observation_count = n_obs

        print(f"\nPooled training observations: {n_obs}")

        rows = []
        best_model = None
        best_bic = float("inf")

        for restart in range(self.cfg.n_restarts):
            seed = self.cfg.random_seed + restart

            print(f"\n  Restart {restart + 1}/{self.cfg.n_restarts} (seed={seed})...")

            model = self.fit_model(
                X_train,
                train_lengths,
                self.cfg.n_states,
                self.cfg.covariance_type,
                seed,
            )

            if model is None:
                print(f"    Fit failed, skipping")
                continue

            train_ll = model.score(X_train, lengths=train_lengths)
            n_params = self.estimate_n_params(model)

            aic = self.calculate_aic(train_ll, n_params)
            bic = self.calculate_bic(train_ll, n_params, n_obs)

            # Validation forecasting
            val_predictions = []
            val_actual = []

            for asset in self.assets:
                train_filtered_end = self._last_filtered_state(
                    model,
                    train_scaled[asset],
                )

                pred_df = self.evaluate_sequence(
                    model,
                    val_scaled[asset],
                    log_return_mean,
                    log_return_std,
                    start_filtered=train_filtered_end,
                )
                val_predictions.extend(pred_df["predicted_return"].to_numpy())
                val_actual.extend(pred_df["actual_return"].to_numpy())

            val_predictions = np.asarray(val_predictions)
            val_actual = np.asarray(val_actual)

            val_rmse = np.sqrt(mean_squared_error(val_actual, val_predictions))
            val_mae = mean_absolute_error(val_actual, val_predictions)

            converged = bool(model.monitor_.converged)
            iterations = int(model.monitor_.iter)

            row = {
                "restart": restart,
                "random_state": seed,
                "train_log_likelihood": train_ll,
                "n_parameters": n_params,
                "AIC": aic,
                "BIC": bic,
                "validation_RMSE": val_rmse,
                "validation_MAE": val_mae,
                "converged": converged,
                "iterations": iterations,
            }

            rows.append(row)

            print(f"    Train LL: {train_ll:.4f}")
            print(f"    BIC: {bic:.3f}")
            print(f"    Val RMSE: {val_rmse:.8f}")
            print(f"    Val MAE: {val_mae:.8f}")
            print(f"    Converged: {converged} ({iterations} iterations)")

            if bic < best_bic:
                best_bic = bic
                best_model = model
                print(f"    ✓ New best BIC: {bic:.3f}")

        results_df = pd.DataFrame(rows)

        if best_model is None:
            raise RuntimeError("All restarts failed for baseline configuration")

        results_df.to_csv(
            self.result_dir / "baseline_restarts.csv",
            index=False,
        )

        print(f"\n{'=' * 80}")
        print("BASELINE SELECTION COMPLETE")
        print(f"{'=' * 80}")
        print(f"Best BIC: {best_bic:.3f}")
        print(f"Restart results saved to: {self.result_dir / 'baseline_restarts.csv'}")

        return best_model, results_df

    # -----------------------------------------------------------------------
    # Final refit
    # -----------------------------------------------------------------------

    def refit_final_model(
        self,
        train_scaled: Dict[str, np.ndarray],
        val_scaled: Dict[str, np.ndarray],
        selected_model: GaussianHMM,
    ) -> GaussianHMM:
        print("\n" + "=" * 80)
        print("REFITTING SELECTED MODEL ON TRAIN + VALIDATION")
        print("=" * 80)

        # Pool train + validation
        X_train_val = np.vstack([
            train_scaled[asset] for asset in self.assets
        ] + [
            val_scaled[asset] for asset in self.assets
        ])
        train_val_lengths = [
            len(train_scaled[asset]) for asset in self.assets
        ] + [
            len(val_scaled[asset]) for asset in self.assets
        ]

        print(f"\nPooled train+validation observations: {len(X_train_val)}")

        # Refit with same configuration
        final_model = GaussianHMM(
            n_components=selected_model.n_components,
            covariance_type=selected_model.covariance_type,
            n_iter=self.cfg.n_iter,
            tol=self.cfg.tol,
            random_state=self.cfg.random_seed,
            init_params="stmc",
        )

        final_model.fit(X_train_val, lengths=train_val_lengths)

        print(f"Refit converged: {final_model.monitor_.converged}")
        print(f"Refit iterations: {final_model.monitor_.iter}")

        return final_model

    # -----------------------------------------------------------------------
    # Test evaluation
    # -----------------------------------------------------------------------

    def evaluate_test_set(
        self,
        final_model: GaussianHMM,
        train_scaled: Dict[str, np.ndarray],
        val_scaled: Dict[str, np.ndarray],
        test_scaled: Dict[str, np.ndarray],
        log_return_mean: float,
        log_return_std: float,
    ) -> Dict[str, pd.DataFrame]:
        print("\n" + "=" * 80)
        print("TEST SET EVALUATION")
        print("=" * 80)

        test_results = {}

        for asset in self.assets:
            # Get filtered state at end of train+validation
            train_val_scaled = np.vstack([train_scaled[asset], val_scaled[asset]])
            train_val_filtered_end = self._last_filtered_state(
                final_model,
                train_val_scaled,
            )

            # Evaluate test set
            pred_df = self.evaluate_sequence(
                final_model,
                test_scaled[asset],
                log_return_mean,
                log_return_std,
                start_filtered=train_val_filtered_end,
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
    # State decoding and regime analysis
    # -----------------------------------------------------------------------

    def decode_states(
        self,
        model: GaussianHMM,
        train_scaled: Dict[str, np.ndarray],
        val_scaled: Dict[str, np.ndarray],
        test_scaled: Dict[str, np.ndarray],
    ) -> Dict[str, pd.DataFrame]:
        print("\n" + "=" * 80)
        print("DECODING STATES AND REGIME ANALYSIS")
        print("=" * 80)

        # Label states based on training data
        all_train_filtered = []
        for asset in self.assets:
            filtered = self._filter_sequence(model, train_scaled[asset])
            all_train_filtered.append(filtered)

        all_train_filtered = np.vstack(all_train_filtered)
        state_mean_returns = np.asarray(model.means_, dtype=float)[:, 0]

        # Sort states by mean return (most positive = bull, most negative = bear)
        state_order = np.argsort(state_mean_returns)
        state_labels = {}
        for idx, state_idx in enumerate(state_order):
            if idx == 0:
                label = "bear"
            elif idx == len(state_order) - 1:
                label = "bull"
            else:
                label = "neutral"
            state_labels[state_idx] = label

        print(f"\nState labels (by mean return):")
        for state_idx in range(model.n_components):
            print(f"  State {state_idx + 1}: {state_labels[state_idx]} (mean={state_mean_returns[state_idx]:.6f})")

        # Decode all sequences
        regime_data = {}

        for asset in self.assets:
            # Train
            train_filtered = self._filter_sequence(model, train_scaled[asset])
            train_states = np.argmax(train_filtered, axis=1)
            train_regime_df = pd.DataFrame({
                "state": train_states,
                "regime": [state_labels[s] for s in train_states],
            }, index=train_scaled[asset].index if hasattr(train_scaled[asset], 'index') else None)

            # Validation
            train_filtered_end = self._last_filtered_state(model, train_scaled[asset])
            val_filtered = self._filter_sequence(model, val_scaled[asset], initial_filtered=train_filtered_end)
            val_states = np.argmax(val_filtered, axis=1)
            val_regime_df = pd.DataFrame({
                "state": val_states,
                "regime": [state_labels[s] for s in val_states],
            }, index=val_scaled[asset].index if hasattr(val_scaled[asset], 'index') else None)

            # Test
            val_filtered_end = self._last_filtered_state(model, val_scaled[asset], initial_filtered=train_filtered_end)
            test_filtered = self._filter_sequence(model, test_scaled[asset], initial_filtered=val_filtered_end)
            test_states = np.argmax(test_filtered, axis=1)
            test_regime_df = pd.DataFrame({
                "state": test_states,
                "regime": [state_labels[s] for s in test_states],
            }, index=test_scaled[asset].index if hasattr(test_scaled[asset], 'index') else None)

            regime_data[asset] = {
                "train": train_regime_df,
                "validation": val_regime_df,
                "test": test_regime_df,
            }

            print(f"\n{asset} regime distribution:")
            print(f"  Train: {train_regime_df['regime'].value_counts().to_dict()}")
            print(f"  Validation: {val_regime_df['regime'].value_counts().to_dict()}")
            print(f"  Test: {test_regime_df['regime'].value_counts().to_dict()}")

        return regime_data

    # -----------------------------------------------------------------------
    # Main experiment flow
    # -----------------------------------------------------------------------

    def run(self):
        print("\n" + "=" * 80)
        print("BASELINE HOURLY HMM EXPERIMENT")
        print("=" * 80)
        print(f"\nConfiguration:")
        print(f"  Assets: {self.cfg.assets}")
        print(f"  Period: {self.cfg.start_date} to {self.cfg.end_date}")
        print(f"  Fixed states: {self.cfg.n_states}")
        print(f"  Fixed covariance: {self.cfg.covariance_type}")
        print(f"  Restarts: {self.cfg.n_restarts}")
        print(f"  Max EM iterations: {self.cfg.n_iter}")

        # 1. Load data
        asset_data = self.load_data()

        # 2. Split data
        train_data, val_data, test_data = self.split_data(asset_data)

        # 3. Fit standardizer (all features, same as optimized HMM)
        feature_mean, feature_std = self.fit_standardizer(train_data)

        # 4. Standardize
        train_scaled = {
            asset: self.standardize_sequence(df, feature_mean, feature_std)
            for asset, df in train_data.items()
        }
        val_scaled = {
            asset: self.standardize_sequence(df, feature_mean, feature_std)
            for asset, df in val_data.items()
        }
        test_scaled = {
            asset: self.standardize_sequence(df, feature_mean, feature_std)
            for asset, df in test_data.items()
        }

        # 5. Baseline model selection (fixed configuration)
        selected_model, restart_results = self.select_baseline_model(
            train_scaled,
            val_scaled,
            feature_mean,
            feature_std,
        )

        # 6. Save selected model info
        selected_info = {
            "n_states": int(selected_model.n_components),
            "covariance_type": str(selected_model.covariance_type),
            "n_restarts": int(self.cfg.n_restarts),
            "selection_criterion": "lowest training-set BIC among 5 restarts (fixed configuration)",
            "best_restart": int(restart_results.loc[restart_results["BIC"].idxmin(), "restart"]),
            "train_log_likelihood": float(
                restart_results.loc[restart_results["BIC"].idxmin(), "train_log_likelihood"]
            ),
            "n_parameters": int(
                restart_results.loc[restart_results["BIC"].idxmin(), "n_parameters"]
            ),
            "AIC": float(restart_results.loc[restart_results["BIC"].idxmin(), "AIC"]),
            "BIC": float(restart_results.loc[restart_results["BIC"].idxmin(), "BIC"]),
            "validation_RMSE": float(
                restart_results.loc[restart_results["BIC"].idxmin(), "validation_RMSE"]
            ),
            "validation_MAE": float(
                restart_results.loc[restart_results["BIC"].idxmin(), "validation_MAE"]
            ),
        }

        with open(self.result_dir / "selected_baseline_model.json", "w") as f:
            json.dump(selected_info, f, indent=2)

        # 7. Final refit on train + validation
        final_model = self.refit_final_model(
            train_scaled,
            val_scaled,
            selected_model,
        )

        # 8. Test evaluation
        test_results = self.evaluate_test_set(
            final_model,
            train_scaled,
            val_scaled,
            test_scaled,
            feature_mean,
            feature_std,
        )

        # 9. Save test forecasts
        for asset, pred_df in test_results.items():
            pred_df.to_csv(
                self.forecast_dir / f"{asset}_test_forecasts.csv",
                index=False,
            )

        # 10. State decoding
        regime_data = self.decode_states(
            final_model,
            train_scaled,
            val_scaled,
            test_scaled,
        )

        # 11. Save transition matrix
        transmat_df = pd.DataFrame(
            final_model.transmat_,
            index=[f"State {i + 1}" for i in range(final_model.n_components)],
            columns=[f"State {i + 1}" for i in range(final_model.n_components)],
        )
        transmat_df.to_csv(self.result_dir / "transition_matrix.csv")

        # 12. Save state characteristics
        state_means = pd.DataFrame(
            final_model.means_,
            columns=self.FEATURE_COLS,
            index=[f"State {i + 1}" for i in range(final_model.n_components)],
        )
        state_means.to_csv(self.result_dir / "state_means.csv")

        # 13. Trading backtest (regime-based, same as optimized HMM)
        if self.cfg.enable_trading_backtest:
            self.run_trading_backtest(final_model, test_scaled, test_data)

        print("\n" + "=" * 80)
        print("BASELINE EXPERIMENT COMPLETE")
        print("=" * 80)
        print(f"\nResults saved to: {self.output_dir}")

    # -----------------------------------------------------------------------
    # Trading backtest (regime-based, same as optimized HMM)
    # -----------------------------------------------------------------------

    def run_trading_backtest(
        self,
        final_model: GaussianHMM,
        test_scaled: Dict[str, np.ndarray],
        test_data: Dict[str, pd.DataFrame],
    ) -> Optional[pd.DataFrame]:
        """Run trading backtest using HMM regime assignments."""
        print("\n" + "=" * 80)
        print("TRADING BACKTEST (FIXED HMM)")
        print("=" * 80)

        trading_dir = self.output_dir / "trading"
        trading_dir.mkdir(parents=True, exist_ok=True)

        try:
            all_rows = []
            summaries = []

            for asset in self.assets:
                # Get regime assignments for test set
                filtered = self._filter_sequence(final_model, test_scaled[asset])
                regime_assignments = np.argmax(filtered, axis=1)

                # Get test data
                df = test_data[asset].copy()
                # Export 1-based state numbering for readability
                df["regime"] = regime_assignments + 1

                # Map regimes to positions based on state means
                # Bull regime (positive mean log return) = LONG, bear/neutral = FLAT
                state_means = final_model.means_[:, 0]  # log_return feature
                bull_states = [i + 1 for i, mean in enumerate(state_means) if mean > 0]

                # Map regime to position
                df["position"] = df["regime"].apply(
                    lambda x: 1.0 if x in bull_states else 0.0
                )

                # ENFORCE SIGNAL LAG: Use t-1 regime for t position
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

                # Risk metrics (same convention as optimized HMM:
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
                summary_df.to_csv(trading_dir / "fixed_hmm_trading_performance_summary.csv", index=False)

                all_backtests = pd.concat(all_rows, ignore_index=True)
                all_backtests.to_csv(trading_dir / "fixed_hmm_all_assets_trading_backtest.csv", index=False)

                # Save config
                config = {
                    "strategy": "Fixed HMM regime-based (bull=LONG, bear/neutral=FLAT)",
                    "transaction_fee_bps": self.cfg.transaction_fee_bps,
                    "slippage_bps": self.cfg.slippage_bps,
                    "min_holding_periods": self.cfg.min_holding_periods,
                    "bull_states": bull_states,
                }

                with open(trading_dir / "fixed_hmm_trading_config.json", "w") as f:
                    json.dump(config, f, indent=2)

                print(f"\n✅ Fixed HMM trading backtest results saved to: {trading_dir}")
                print(summary_df.to_string(index=False))

                return summary_df

        except Exception as e:
            print(f"⚠️ Fixed HMM trading backtest failed: {e}")
            return None


if __name__ == "__main__":
    config = BaselineHourlyConfig()
    experiment = BaselineHourlyExperiment(config)
    experiment.run()
