from __future__ import annotations

"""
AUTHORITATIVE MASTER'S THESIS EXPERIMENT - HOURLY DATA
Global Gaussian HMM for Cryptocurrency Regime Detection and Forecasting

Protocol
--------
- BTC-USD, ETH-USD, LTC-USD
- HOURLY candles (3600 second granularity)
- Global HMM fitted jointly to three independent sequences
- 60/20/20 chronological train/validation/test split
- Candidate states: 2-6
- Covariance types: full, diag, tied, spherical
- Multiple random restarts per specification
- Training-only standardisation
- Model selection: minimum training-set BIC within the predefined candidate set
- Validation RMSE/MAE: out-of-sample forecasting diagnostics, not selection criteria
- AIC/BIC: training-set information criteria
- Final model: selected specification refitted on train + validation
- Test set: untouched until final evaluation
- Forecast: filtered probabilities -> transition matrix -> expected next return
- MAPE deliberately excluded for log-return targets
- DM test: HMM versus random-walk/no-change return benchmark
- State labels derived from training information only

HOURLY-SPECIFIC ADJUSTMENTS
----------------------------
- Rolling volatility window: 24 hours (1 day) instead of 20 days
- Higher transaction costs due to increased trading frequency
- Shorter time period to manage data volume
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
# These are handled by numerical stability measures in the code
warnings.filterwarnings("ignore", message=".*divide by zero encountered in matmul")
warnings.filterwarnings("ignore", message=".*overflow encountered in matmul")
warnings.filterwarnings("ignore", message=".*invalid value encountered in matmul")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class HourlyExperimentConfig:
    assets: Tuple[str, ...] = ("BTC-USD", "ETH-USD", "LTC-USD")
    start_date: str = "2024-01-01T00:00:00Z"  # Shorter period for reasonable runtime (~2-3 min vs ~22 min)
    end_date: str = "2026-01-01T00:00:00Z"

    state_range: Tuple[int, ...] = (2, 3, 4, 5, 6)
    covariance_types: Tuple[str, ...] = (
        "full", "diag", "tied", "spherical"
    )

    n_restarts: int = 5
    n_iter: int = 300
    tol: float = 1e-4
    random_seed: int = 20260910

    train_fraction: float = 0.60
    validation_fraction: float = 0.20

    rolling_vol_window: int = 24  # 24 hours = 1 day for hourly data
    granularity: int = 3600  # Hourly candles in seconds

    output_dir: str = "reports/hmm_experiment_hourly"
    
    # Trading backtest configuration (regime-based, same as daily experiment)
    enable_trading_backtest: bool = True
    transaction_fee_bps: float = 7.0  # Fee component
    slippage_bps: float = 3.0  # Slippage component
    signal_threshold: float = 0.0  # Not used in regime-based strategy
    min_holding_periods: int = 3  # Minimum holding period in hours - adjusted for 10-30 trades
    
    # Parallelization benchmark configuration
    enable_parallelization_benchmark: bool = True
    benchmark_workers: Tuple[int, ...] = (1, 2, 4, 8)
    # Use all 20 configurations × 5 restarts = 100 model fits for comprehensive benchmark
    benchmark_full_search: bool = True


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------

class HourlyThesisExperiment:

    FEATURE_COLS = [
        "log_return",
        "range_pct",
        "vol_change",
        "rolling_vol",
    ]

    def __init__(self, config: HourlyExperimentConfig = HourlyExperimentConfig()):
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
        print("LOADING HOURLY DATA")
        print("=" * 80)

        asset_data = {}

        for asset in self.assets:
            print(f"\nLoading {asset} hourly candles...")

            df = fetch_coinbase_candles(
                product_id=asset,
                start_iso=self.cfg.start_date,
                end_iso=self.cfg.end_date,
                granularity=self.cfg.granularity,  # 3600 for hourly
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

            # DATA INTEGRITY: Ensure monotonically increasing timestamps
            if not df.index.is_monotonic_increasing:
                raise ValueError(f"{asset}: Timestamps are not monotonically increasing.")

            asset_data[asset] = df

            print(
                f"  {asset}: {len(df)} hourly observations | "
                f"{df.index.min()} -> {df.index.max()} | "
                f"unique timestamps: {df.index.nunique()}"
            )

        # Handle small length differences by truncating to minimum length
        lengths = {a: len(asset_data[a]) for a in self.assets}
        if len(set(lengths.values())) != 1:
            min_length = min(lengths.values())
            print(f"Assets have different observation counts. Truncating to minimum: {min_length}")
            for asset in self.assets:
                if len(asset_data[asset]) > min_length:
                    asset_data[asset] = asset_data[asset].iloc[:min_length].copy()
                    print(f"  {asset}: truncated from {lengths[asset]} to {min_length}")

        return asset_data

    def create_split(
        self, asset_data: Dict[str, pd.DataFrame]
    ) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Dict[str, pd.DataFrame]]:

        n = len(asset_data[self.assets[0]])

        train_end = int(n * self.cfg.train_fraction)
        val_end = int(n * (self.cfg.train_fraction + self.cfg.validation_fraction))

        train, val, test = {}, {}, {}

        for asset in self.assets:
            df = asset_data[asset]

            train[asset] = df.iloc[:train_end].copy()
            val[asset] = df.iloc[train_end:val_end].copy()
            test[asset] = df.iloc[val_end:].copy()

            # DATA INTEGRITY: Verify no duplicates in splits
            for split_name, split_df in [("train", train[asset]), ("val", val[asset]), ("test", test[asset])]:
                if split_df.index.nunique() != len(split_df):
                    raise ValueError(
                        f"{asset} {split_name} split contains duplicate timestamps: "
                        f"{len(split_df)} rows but {split_df.index.nunique()} unique dates."
                    )

        split_rows = []

        for asset in self.assets:
            for name, frame in [
                ("train", train[asset]),
                ("validation", val[asset]),
                ("test", test[asset]),
            ]:
                split_rows.append({
                    "asset": asset,
                    "split": name,
                    "observations": len(frame),
                    "start_date": str(frame.index[0]),
                    "end_date": str(frame.index[-1]),
                    "percentage": (
                        100 * len(frame) / len(asset_data[asset])
                    ),
                })

        split_df = pd.DataFrame(split_rows)
        split_df.to_csv(self.result_dir / "train_validation_test_split.csv",
                        index=False)

        with open(self.result_dir / "experiment_config.json", "w") as f:
            json.dump(
                {
                    "config": asdict(self.cfg),
                    "features": self.FEATURE_COLS,
                    "split": split_rows,
                },
                f,
                indent=2,
                default=list,
            )

        print("\nSPLIT")
        print(split_df.to_string(index=False))

        return train, val, test

    # -----------------------------------------------------------------------
    # Standardisation
    # -----------------------------------------------------------------------

    def fit_standardizer(
        self, train_data: Dict[str, pd.DataFrame]
    ) -> Tuple[np.ndarray, np.ndarray]:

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

        return mean, std

    def transform_data(
        self,
        data: Dict[str, pd.DataFrame],
        mean: np.ndarray,
        std: np.ndarray,
    ) -> Dict[str, np.ndarray]:

        transformed = {}

        for asset in self.assets:
            X = data[asset][self.FEATURE_COLS].to_numpy(dtype=float)
            transformed[asset] = (X - mean) / std

        return transformed

    # -----------------------------------------------------------------------
    # Sequence handling
    # -----------------------------------------------------------------------

    def stack_sequences(
        self, data: Dict[str, np.ndarray]
    ) -> Tuple[np.ndarray, List[int]]:

        sequences = [data[a] for a in self.assets]
        lengths = [len(x) for x in sequences]

        return np.vstack(sequences), lengths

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

        # Initial state distribution: n - 1
        # Transition matrix: n * (n - 1)
        # Means: n * d
        # Covariance parameters depend on covariance_type.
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
    # Gaussian emission log densities
    # -----------------------------------------------------------------------

    @staticmethod
    def _log_gaussian_density(
        X: np.ndarray,
        means: np.ndarray,
        covars: np.ndarray,
        covariance_type: str,
        model: Optional[GaussianHMM] = None,
    ) -> np.ndarray:
        """Return log emission densities in a version-safe way.

        Prefer hmmlearn's own Gaussian implementation when a fitted model is
        available. This is important because ``GaussianHMM.covars_`` has
        changed representation across hmmlearn versions (e.g. diagonal and
        spherical covariances may be exposed in expanded matrix form). A
        hand-written parser is retained as a defensive fallback.
        """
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
                    raise ValueError(f"Unsupported diag covariance shape: {covars.shape}")
            elif covariance_type == "tied":
                cov = covars[0] if covars.ndim == 3 else covars
            elif covariance_type == "spherical":
                raw = np.asarray(covars[k], dtype=float)
                if raw.ndim == 0:
                    var = float(raw)
                elif raw.ndim == 1:
                    var = float(np.mean(raw))
                elif raw.ndim == 2:
                    var = float(np.mean(np.diag(raw)))
                else:
                    raise ValueError(f"Unsupported spherical covariance shape: {raw.shape}")
                cov = np.eye(n_features) * var
            else:
                raise ValueError(f"Unknown covariance type: {covariance_type}")

            cov = np.asarray(cov, dtype=float)
            cov = 0.5 * (cov + cov.T) + eps * np.eye(n_features)
            sign, logdet = np.linalg.slogdet(cov)
            if sign <= 0 or not np.isfinite(logdet):
                raise ValueError(f"Invalid covariance for state {k}.")
            try:
                inv = np.linalg.inv(cov)
            except np.linalg.LinAlgError as exc:
                raise ValueError(f"Singular covariance for state {k}.") from exc
            maha = np.einsum("ni,ij,nj->n", diff, inv, diff)
            out[:, k] = -0.5 * (n_features * np.log(2.0 * np.pi) + logdet + maha)

        if not np.all(np.isfinite(out)):
            raise ValueError("Non-finite Gaussian log-emissions.")
        return out

    @staticmethod
    def _normalise_probabilities(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        total = float(values.sum())
        if not np.isfinite(total) or total <= 0:
            raise FloatingPointError(
                "State-probability normalisation failed."
            )
        return values / total

    def _filter_sequence(
        self,
        model: GaussianHMM,
        sequence: np.ndarray,
        initial_filtered: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Forward-filter P(S_t | O_1:t) using stable log-space recursion.

        If ``initial_filtered`` is supplied, it is the posterior state
        distribution at the final observation immediately preceding
        ``sequence``. The transition matrix is therefore applied before the
        first observation in ``sequence`` is incorporated.
        """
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
            # The supplied posterior belongs to the observation immediately
            # before X[0], so transition to the current period first.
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
        """
        For each t in sequence[:-1], form a forecast for t+1:

            gamma_t = P(S_t | O_1:t)
            p_{t+1} = gamma_t A
            rhat_{t+1} = sum_j p_{t+1,j} mu_j

        The actual target is sequence[t+1, 0] on the original return scale.
        """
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

    def filtered_one_step_forecasts(
        self,
        model: GaussianHMM,
        sequence: np.ndarray,
        log_return_mean: float,
        log_return_std: float,
        start_filtered: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Produce a one-step forecast for every target observation.

        For target t+1, only information through t is used:
        gamma_t = P(S_t | O_1:t), p_{t+1} = gamma_t A, and
        E[r_{t+1}|O_1:t] = p_{t+1} mu.
        """
        X = np.asarray(sequence, dtype=float)
        if len(X) == 0:
            return np.array([]), np.array([]), np.empty((0, model.n_components))

        A = np.asarray(model.transmat_, dtype=float)
        state_means = np.asarray(model.means_, dtype=float)[:, 0]
        filtered = self._filter_sequence(model, X, initial_filtered=start_filtered)

        # For the first target in a segment, the information set is the
        # posterior at the end of the preceding segment. For subsequent
        # targets, use the posterior after the preceding observation.
        if start_filtered is None:
            # No preceding history exists: the first target cannot be forecast
            # without using its own observation, so omit it from evaluation.
            if len(X) == 1:
                return np.array([]), np.array([]), filtered
            next_probs = filtered[:-1] @ A
            predicted_std = next_probs @ state_means
            actual_std = X[1:, 0]
        else:
            prior = np.asarray(start_filtered, dtype=float).reshape(-1)
            prior = np.clip(prior, 1e-300, None); prior /= prior.sum()
            first_next = prior @ A
            next_probs = np.vstack([first_next, filtered[:-1] @ A])
            predicted_std = next_probs @ state_means
            actual_std = X[:, 0]

        predicted = predicted_std * self._return_scale_scalar(log_return_std, "log_return_std") + self._return_scale_scalar(log_return_mean, "log_return_mean")
        actual = actual_std * self._return_scale_scalar(log_return_std, "log_return_std") + self._return_scale_scalar(log_return_mean, "log_return_mean")
        return np.asarray(predicted, dtype=float), np.asarray(actual, dtype=float), filtered

    def evaluate_sequence(
        self,
        model: GaussianHMM,
        sequence: np.ndarray,
        log_return_mean: float,
        log_return_std: float,
        start_filtered: Optional[np.ndarray] = None,
    ) -> pd.DataFrame:
        predicted, actual, filtered = self.filtered_one_step_forecasts(
            model,
            sequence,
            log_return_mean,
            log_return_std,
            start_filtered=start_filtered,
        )

        # Align the state probabilities with the information set used for
        # each forecast.  When start_filtered is supplied (validation/test
        # segment), the first forecast is generated from the posterior at the
        # end of the preceding segment; subsequent forecasts use the posterior
        # after the preceding observation in the current segment.
        n_forecasts = len(predicted)
        if len(actual) != n_forecasts:
            raise RuntimeError(
                f"Forecast/actual length mismatch: predicted={n_forecasts}, "
                f"actual={len(actual)}, sequence={len(sequence)}, "
                f"start_filtered={start_filtered is not None}."
            )

        if start_filtered is None:
            origin_probs = filtered[:-1]
            steps = np.arange(1, n_forecasts + 1)
        else:
            prior = np.asarray(start_filtered, dtype=float).reshape(-1)
            if prior.shape[0] != filtered.shape[1]:
                raise RuntimeError(
                    f"Initial state distribution has {prior.shape[0]} states, "
                    f"but filtered output has {filtered.shape[1]}."
                )
            origin_probs = np.vstack([prior, filtered[:-1]])
            steps = np.arange(1, n_forecasts + 1)

        if len(origin_probs) != n_forecasts:
            raise RuntimeError(
                f"Origin-probability length mismatch: probs={len(origin_probs)}, "
                f"forecasts={n_forecasts}."
            )

        data = {
            "step": steps,
            "actual_return": np.asarray(actual, dtype=float),
            "predicted_return": np.asarray(predicted, dtype=float),
        }
        for j in range(filtered.shape[1]):
            data[f"filtered_prob_state_{j+1}"] = origin_probs[:, j]

        return pd.DataFrame(data)

    def _last_filtered_state(
        self,
        model: GaussianHMM,
        sequence: np.ndarray,
        initial_filtered: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        filtered = self._filter_sequence(
            model,
            sequence,
            initial_filtered=initial_filtered,
        )
        if len(filtered) == 0:
            raise ValueError("Cannot obtain a filtered state from empty sequence.")
        return filtered[-1].copy()

    # -----------------------------------------------------------------------
    # Model selection
    # -----------------------------------------------------------------------

    def run_model_selection(
        self,
        train_scaled: Dict[str, np.ndarray],
        val_scaled: Dict[str, np.ndarray],
        log_return_mean: float,
        log_return_std: float,
    ) -> Tuple[dict, pd.DataFrame]:

        print("\n" + "=" * 80)
        print("MODEL SELECTION")
        print("=" * 80)

        X_train, train_lengths = self.stack_sequences(train_scaled)

        rows = []

        for n_states in self.cfg.state_range:
            for cov_type in self.cfg.covariance_types:

                print(
                    f"\nConfiguration: states={n_states}, "
                    f"covariance={cov_type}"
                )

                best_for_config = None

                for restart in range(self.cfg.n_restarts):
                    seed = self.cfg.random_seed + restart

                    model = self.fit_model(
                        X_train,
                        train_lengths,
                        n_states,
                        cov_type,
                        seed,
                    )

                    if model is None:
                        continue

                    train_ll = model.score(
                        X_train,
                        lengths=train_lengths,
                    )

                    n_params = self.estimate_n_params(model)
                    n_obs = len(X_train)

                    aic = self.calculate_aic(train_ll, n_params)
                    bic = self.calculate_bic(
                        train_ll,
                        n_params,
                        n_obs,
                    )

                    # Validation forecasting is performed separately for
                    # each asset sequence. The filtered state distribution at
                    # the end of each training segment is carried into its
                    # validation segment, preserving the chronological
                    # information set without using validation observations
                    # before their forecasts are made.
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
                        val_predictions.extend(
                            pred_df["predicted_return"].to_numpy()
                        )
                        val_actual.extend(
                            pred_df["actual_return"].to_numpy()
                        )

                    val_predictions = np.asarray(val_predictions)
                    val_actual = np.asarray(val_actual)

                    val_rmse = np.sqrt(
                        mean_squared_error(
                            val_actual,
                            val_predictions,
                        )
                    )
                    val_mae = mean_absolute_error(
                        val_actual,
                        val_predictions,
                    )

                    converged = bool(model.monitor_.converged)
                    iterations = int(model.monitor_.iter)

                    row = {
                        "n_states": n_states,
                        "covariance_type": cov_type,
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

                    if (
                        best_for_config is None
                        or (bic, val_rmse) < (
                            best_for_config["BIC"],
                            best_for_config["validation_RMSE"],
                        )
                    ):
                        best_for_config = {
                            **row,
                            "model": model,
                        }

                if best_for_config is not None:
                    print(
                        f"  Best restart: {best_for_config['restart']} | "
                        f"Val RMSE={best_for_config['validation_RMSE']:.8f} | "
                        f"BIC={best_for_config['BIC']:.3f}"
                    )

        all_results = pd.DataFrame(rows)

        if all_results.empty:
            raise RuntimeError("No HMM candidate models fitted successfully.")

        all_results.to_csv(
            self.result_dir / "model_selection_all_restarts.csv",
            index=False,
        )

        # Best restart for each hyperparameter configuration is the one with
        # the lowest training-set BIC. Validation forecasting metrics are
        # reported independently and are not used to choose the model.
        summary = (
            all_results
            .sort_values(["BIC", "validation_RMSE"])
            .groupby(["n_states", "covariance_type"], as_index=False)
            .first()
            .sort_values(["BIC", "validation_RMSE"])
            .reset_index(drop=True)
        )

        summary.to_csv(
            self.result_dir / "model_selection_summary.csv",
            index=False,
        )

        # PRIMARY selection criterion: minimum BIC within the predefined
        # candidate set. Validation RMSE is retained as an out-of-sample
        # forecasting diagnostic rather than a second selection target.
        selected_row = summary.iloc[0]

        selected_model = self.fit_model(
            X_train,
            train_lengths,
            int(selected_row["n_states"]),
            selected_row["covariance_type"],
            int(selected_row["random_state"]),
        )

        if selected_model is None:
            raise RuntimeError("Could not refit selected validation model.")

        selected = {
            "n_states": int(selected_row["n_states"]),
            "covariance_type": selected_row["covariance_type"],
            "restart": int(selected_row["restart"]),
            "random_state": int(selected_row["random_state"]),
            "validation_RMSE": float(selected_row["validation_RMSE"]),
            "validation_MAE": float(selected_row["validation_MAE"]),
            "train_log_likelihood": float(
                selected_row["train_log_likelihood"]
            ),
            "n_parameters": int(selected_row["n_parameters"]),
            "AIC": float(selected_row["AIC"]),
            "BIC": float(selected_row["BIC"]),
            "selection_criterion": "minimum training-set BIC within predefined candidate set",
        }

        with open(self.result_dir / "selected_model.json", "w") as f:
            json.dump(selected, f, indent=2)

        print("\nSELECTED MODEL")
        print(json.dumps(selected, indent=2))

        return {
            **selected,
            "model": selected_model,
        }, summary

    # -----------------------------------------------------------------------
    # Final model
    # -----------------------------------------------------------------------

    def refit_final_model(
        self,
        train_scaled: Dict[str, np.ndarray],
        val_scaled: Dict[str, np.ndarray],
        selected: dict,
    ) -> GaussianHMM:

        combined = {
            asset: np.vstack([
                train_scaled[asset],
                val_scaled[asset],
            ])
            for asset in self.assets
        }

        X, lengths = self.stack_sequences(combined)

        model = self.fit_model(
            X,
            lengths,
            selected["n_states"],
            selected["covariance_type"],
            selected["random_state"],
        )

        if model is None:
            raise RuntimeError("Final model refit failed.")

        final_info = {
            "n_states": int(model.n_components),
            "covariance_type": model.covariance_type,
            "n_parameters": self.estimate_n_params(model),
            "train_plus_validation_log_likelihood": float(
                model.score(X, lengths=lengths)
            ),
            "converged": bool(model.monitor_.converged),
            "iterations": int(model.monitor_.iter),
        }

        with open(self.result_dir / "final_model_info.json", "w") as f:
            json.dump(final_info, f, indent=2)

        print("\nFINAL MODEL REFIT")
        print(json.dumps(final_info, indent=2))

        return model

    # -----------------------------------------------------------------------
    # Test forecasting
    # -----------------------------------------------------------------------

    def evaluate_test(
        self,
        final_model: GaussianHMM,
        train_scaled: Dict[str, np.ndarray],
        val_scaled: Dict[str, np.ndarray],
        test_scaled: Dict[str, np.ndarray],
        test_data: Dict[str, pd.DataFrame],
        log_return_mean: float,
        log_return_std: float,
    ) -> pd.DataFrame:
        print("\n" + "=" * 80)
        print("FINAL TEST FORECASTING")
        print("=" * 80)

        all_metrics = []

        for asset in self.assets:
            history = np.vstack([
                train_scaled[asset],
                val_scaled[asset],
            ])
            test_seq = test_scaled[asset]

            # Filter only the pre-test history first. No test observation is
            # incorporated before its own one-step-ahead forecast.
            current_filtered = self._last_filtered_state(
                final_model,
                history,
            )

            predictions = []
            actuals = []
            rows = []

            for i in range(len(test_seq)):
                A = np.asarray(final_model.transmat_, dtype=float)
                A = np.clip(A, 1e-300, None)
                A = A / A.sum(axis=1, keepdims=True)
                current_filtered = np.nan_to_num(current_filtered, nan=1.0 / final_model.n_components, posinf=0.0, neginf=0.0)
                current_filtered = np.clip(current_filtered, 1e-300, None)
                current_filtered /= current_filtered.sum()
                next_probs = current_filtered @ A
                next_probs = np.nan_to_num(next_probs, nan=1.0 / final_model.n_components, posinf=0.0, neginf=0.0)
                next_probs = np.clip(next_probs, 1e-300, None)
                next_probs /= next_probs.sum()
                pred_std = next_probs @ np.asarray(final_model.means_, dtype=float)[:, 0]
                pred_return = (
                    float(pred_std) * self._return_scale_scalar(log_return_std, "log_return_std")
                    + self._return_scale_scalar(log_return_mean, "log_return_mean")
                )

                actual_return = (
                    float(test_seq[i, 0]) * self._return_scale_scalar(log_return_std, "log_return_std")
                    + self._return_scale_scalar(log_return_mean, "log_return_mean")
                )

                row = {
                    "asset": asset,
                    "date": str(test_data[asset].index[i]),
                    "actual_return": actual_return,
                    "predicted_return": pred_return,
                }

                for j in range(final_model.n_components):
                    row[f"filtered_prob_state_{j+1}"] = float(
                        current_filtered[j]
                    )
                    row[f"next_prob_state_{j+1}"] = float(
                        next_probs[j]
                    )

                rows.append(row)
                predictions.append(pred_return)
                actuals.append(actual_return)

                # Only after the forecast is recorded is the realised test
                # observation incorporated into the filter.
                emission_log = self._log_gaussian_density(
                    test_seq[i:i+1],
                    final_model.means_,
                    final_model.covars_,
                    final_model.covariance_type,
                    model=final_model,
                )[0]
                emission = np.exp(emission_log - np.max(emission_log))
                current_filtered = self._normalise_probabilities(
                    np.asarray(next_probs, dtype=float) * emission
                )

            forecast_df = pd.DataFrame(rows)

            # DATA INTEGRITY: Verify forecast dataframe has unique dates
            forecast_df["date"] = pd.to_datetime(forecast_df["date"], utc=True)
            if forecast_df["date"].nunique() != len(forecast_df):
                raise ValueError(
                    f"{asset}: Forecast dataframe contains duplicate dates: "
                    f"{len(forecast_df)} rows but {forecast_df['date'].nunique()} unique dates."
                )

            forecast_df.to_csv(
                self.forecast_dir / f"{asset}_test_forecasts.csv",
                index=False,
            )

            predictions = np.asarray(predictions, dtype=float)
            actuals = np.asarray(actuals, dtype=float)
            errors = actuals - predictions

            rmse = float(np.sqrt(np.mean(errors ** 2)))
            mae = float(np.mean(np.abs(errors)))
            actual_std = float(np.std(actuals, ddof=0))
            nrmse = float(rmse / actual_std) if actual_std > 0 else np.nan

            # Directional hit ratio aligned with trading strategy:
            # Trading goes long if predicted_return > 0, else cash
            # Hit if (predicted > 0 and actual > 0) OR (predicted <= 0 and actual <= 0)
            pred_positive = predictions > 0
            actual_positive = actuals > 0
            direction_hit = float(
                np.mean((pred_positive == actual_positive))
            )

            # Random-walk/no-change PRICE benchmark. In log-return space,
            # a random walk in price implies E[r_{t+1}|I_t] = 0.
            rw_predictions = np.zeros_like(actuals)
            rw_errors = actuals - rw_predictions

            dm_stat, dm_p, dm_mean_loss_diff = self.dm_test(
                errors,
                rw_errors,
                loss="squared",
            )

            metrics = {
                "asset": asset,
                "observations": len(actuals),
                "MAE": mae,
                "RMSE": rmse,
                "NRMSE": nrmse,
                "directional_hit_ratio": direction_hit,
                "HMM_MSE": float(np.mean(errors ** 2)),
                "RW_MSE": float(np.mean(rw_errors ** 2)),
                "DM_statistic": dm_stat,
                "DM_p_value": dm_p,
                "mean_loss_difference_RW_minus_HMM": dm_mean_loss_diff,
            }

            all_metrics.append(metrics)

            print(
                f"\n{asset}: RMSE={rmse:.8f}, "
                f"NRMSE={nrmse:.6f}, "
                f"directional hit={direction_hit:.4f}, "
                f"DM={dm_stat:.4f}, p={dm_p:.4f}"
            )

        metrics_df = pd.DataFrame(all_metrics)
        metrics_df.to_csv(
            self.result_dir / "final_forecasting_metrics.csv",
            index=False,
        )

        return metrics_df

    # -----------------------------------------------------------------------
    # Diebold-Mariano test
    # -----------------------------------------------------------------------

    @staticmethod
    def dm_test(
        model_errors: np.ndarray,
        benchmark_errors: np.ndarray,
        loss: str = "squared",
        lag: Optional[int] = None,
    ) -> Tuple[float, float, float]:
        """
        Diebold-Mariano test for equal predictive accuracy.

        d_t = L(benchmark_t) - L(model_t)

        H0: E[d_t] = 0
        H1: E[d_t] != 0

        A positive statistic means the HMM has lower average loss than the
        benchmark. The implementation uses a HAC long-run variance estimate.
        For one-step-ahead forecasts, lag=0 is the natural default because
        forecast errors are not overlapping.
        """
        e_model = np.asarray(model_errors, dtype=float).reshape(-1)
        e_bench = np.asarray(benchmark_errors, dtype=float).reshape(-1)

        if len(e_model) != len(e_bench):
            raise ValueError("DM inputs must have equal length.")
        n = len(e_model)
        if n < 10:
            raise ValueError("DM test requires at least 10 forecast errors.")

        if loss == "squared":
            loss_model = e_model ** 2
            loss_bench = e_bench ** 2
        elif loss == "absolute":
            loss_model = np.abs(e_model)
            loss_bench = np.abs(e_bench)
        else:
            raise ValueError("loss must be 'squared' or 'absolute'.")

        # Positive d means the benchmark made more loss than the HMM.
        d = loss_bench - loss_model
        mean_d = float(np.mean(d))
        centered = d - mean_d

        if lag is None:
            lag = 0
        lag = min(max(int(lag), 0), n - 1)

        gamma0 = float(np.mean(centered * centered))
        long_run_var = gamma0

        for k in range(1, lag + 1):
            weight = 1.0 - k / (lag + 1.0)
            gamma_k = float(
                np.mean(centered[k:] * centered[:-k])
            )
            long_run_var += 2.0 * weight * gamma_k

        # Guard against tiny negative values from floating-point cancellation.
        long_run_var = max(float(long_run_var), 1e-16)
        se = math.sqrt(long_run_var / n)

        raw_stat = mean_d / se

        # Harvey-Leybourne-Newbold finite-sample correction for h=1.
        h = 1
        correction = math.sqrt(
            (n + 1 - 2 * h + h * (h - 1) / n) / n
        )
        dm_corrected = raw_stat * correction

        p_value = float(
            2.0 * stats.norm.sf(abs(dm_corrected))
        )

        return float(dm_corrected), p_value, mean_d

    # -----------------------------------------------------------------------
    # Regime analysis
    # -----------------------------------------------------------------------

    def analyze_regimes(
        self,
        final_model: GaussianHMM,
        train_scaled: Dict[str, np.ndarray],
        train_data: Dict[str, pd.DataFrame],
        log_return_mean: float,
        log_return_std: float,
    ) -> pd.DataFrame:
        """
        Characterise all latent states.

        The number of hidden states is determined by model selection and is not
        forced into a three-regime taxonomy. For interpretability, each state
        receives a descriptive return-based label derived only from training
        information. With two states this naturally corresponds to a positive-
        return and negative-return regime; with more states, labels are
        descriptive rather than an assertion that exactly three economic
        regimes exist.
        """
        X_train, lengths = self.stack_sequences(train_scaled)

        states = final_model.predict(
            X_train,
            lengths=lengths,
        )

        original_returns = (
            X_train[:, 0] * self._return_scale_scalar(log_return_std, "log_return_std")
            + self._return_scale_scalar(log_return_mean, "log_return_mean")
        )

        rows = []

        for state in range(final_model.n_components):
            mask = states == state
            values = original_returns[mask]

            if len(values) == 0:
                mean_ret = np.nan
                vol = np.nan
                occupancy = 0.0
            else:
                mean_ret = float(np.mean(values))
                vol = float(np.std(values, ddof=0))
                occupancy = float(np.mean(mask))

            if not np.isfinite(mean_ret):
                label = "Unclassified"
            elif mean_ret > 0:
                label = "Positive-return regime"
            elif mean_ret < 0:
                label = "Negative-return regime"
            else:
                label = "Near-zero-return regime"

            rows.append({
                "state": state + 1,
                "training_observations": int(mask.sum()),
                "occupancy": occupancy,
                "mean_log_return": mean_ret,
                "return_volatility": vol,
                "economic_label": label,
                "model_mean_log_return": float(
                    final_model.means_[state, 0] * self._return_scale_scalar(log_return_std, "log_return_std")
                    + self._return_scale_scalar(log_return_mean, "log_return_mean")
                ),
            })

        regime_df = pd.DataFrame(rows)

        diagonal = np.diag(final_model.transmat_)
        regime_df["expected_duration_hours"] = 1.0 / np.maximum(
            1.0 - diagonal,
            1e-12,
        )

        regime_df.to_csv(
            self.regime_dir / "state_characteristics.csv",
            index=False,
        )

        transition_df = pd.DataFrame(
            final_model.transmat_,
            index=[f"S{i+1}" for i in range(final_model.n_components)],
            columns=[f"S{i+1}" for i in range(final_model.n_components)],
        )
        transition_df.to_csv(
            self.regime_dir / "transition_matrix.csv"
        )

        with open(self.regime_dir / "state_labels.json", "w") as f:
            json.dump(
                {
                    str(row["state"]): row["economic_label"]
                    for _, row in regime_df.iterrows()
                },
                f,
                indent=2,
            )

        return regime_df

    # -----------------------------------------------------------------------
    # BIC audit
    # -----------------------------------------------------------------------

    def create_bic_audit(self, selection_df: pd.DataFrame) -> pd.DataFrame:

        audit = selection_df.copy()

        audit["BIC_manual"] = (
            -2.0 * audit["train_log_likelihood"]
            + audit["n_parameters"]
            * np.log(
                # n is the pooled number of training observations across the
                # three independent sequences.
                self._training_observation_count
            )
        )

        audit["BIC_difference"] = (
            audit["BIC_manual"] - audit["BIC"]
        )

        audit.to_csv(
            self.result_dir / "bic_audit.csv",
            index=False,
        )

        return audit

    # -----------------------------------------------------------------------
    # Data integrity report
    # -----------------------------------------------------------------------

    def generate_data_integrity_report(
        self,
        asset_data: Dict[str, pd.DataFrame],
        train_data: Dict[str, pd.DataFrame],
        val_data: Dict[str, pd.DataFrame],
        test_data: Dict[str, pd.DataFrame],
    ) -> pd.DataFrame:
        """Generate comprehensive data integrity report."""
        print("\n" + "=" * 80)
        print("DATA INTEGRITY REPORT")
        print("=" * 80)

        report_rows = []

        for asset in self.assets:
            raw_df = asset_data[asset]
            train_df = train_data[asset]
            val_df = val_data[asset]
            test_df = test_data[asset]

            # Raw data stats
            raw_total = len(raw_df)
            raw_unique = raw_df.index.nunique()
            raw_dup = raw_total - raw_unique

            # Split stats
            train_total = len(train_df)
            train_unique = train_df.index.nunique()
            train_dup = train_total - train_unique

            val_total = len(val_df)
            val_unique = val_df.index.nunique()
            val_dup = val_total - val_unique

            test_total = len(test_df)
            test_unique = test_df.index.nunique()
            test_dup = test_total - test_unique

            row = {
                "asset": asset,
                "raw_total_obs": raw_total,
                "raw_unique_timestamps": raw_unique,
                "raw_duplicates": raw_dup,
                "raw_first_timestamp": str(raw_df.index[0]),
                "raw_last_timestamp": str(raw_df.index[-1]),
                "train_total_obs": train_total,
                "train_unique_timestamps": train_unique,
                "train_duplicates": train_dup,
                "train_start": str(train_df.index[0]),
                "train_end": str(train_df.index[-1]),
                "val_total_obs": val_total,
                "val_unique_timestamps": val_unique,
                "val_duplicates": val_dup,
                "val_start": str(val_df.index[0]),
                "val_end": str(val_df.index[-1]),
                "test_total_obs": test_total,
                "test_unique_timestamps": test_unique,
                "test_duplicates": test_dup,
                "test_start": str(test_df.index[0]),
                "test_end": str(test_df.index[-1]),
                "removed_observations": raw_dup,
                "removal_reason": "duplicate_timestamps_from_coinbase_api_deduplicated_by_keeping_first_occurrence",
            }

            report_rows.append(row)

            print(f"\n{asset}:")
            print(f"  Raw: {raw_total} obs, {raw_unique} unique, {raw_dup} dup")
            print(f"  Train: {train_total} obs, {train_unique} unique, {train_dup} dup")
            print(f"  Val: {val_total} obs, {val_unique} unique, {val_dup} dup")
            print(f"  Test: {test_total} obs, {test_unique} unique, {test_dup} dup")

        report_df = pd.DataFrame(report_rows)
        report_df.to_csv(
            self.result_dir / "data_integrity_report.csv",
            index=False,
        )

        # Final integrity check
        all_pass = all(
            row["raw_duplicates"] == 0 and
            row["train_duplicates"] == 0 and
            row["val_duplicates"] == 0 and
            row["test_duplicates"] == 0
            for row in report_rows
        )

        if all_pass:
            print("\n" + "=" * 80)
            print("DATA INTEGRITY: PASS")
            print("=" * 80)
        else:
            print("\n" + "=" * 80)
            print("DATA INTEGRITY: FAIL - Duplicates detected")
            print("=" * 80)
            raise RuntimeError("Data integrity check failed: duplicate timestamps detected.")

        return report_df

    # -----------------------------------------------------------------------
    # Existing computational experiments
    # -----------------------------------------------------------------------

    def copy_existing_computational_results(self):

        """
        Copy/record existing CPU-scaling and fixed-budget experiments
        without pretending that this script reran them.

        First checks for hourly-specific results, then falls back to generic results.
        The files are only imported if they exist.
        """

        # First try to use hourly-specific results
        hourly_dir = Path("reports/hmm_experiment_hourly/results")
        
        hourly_files = [
            "hourly_cpu_scaling_results.csv",
            "hourly_search_expansion.csv", 
            "hourly_parallelization_performance.csv",
            "hourly_parallelization_summary.json"
        ]
        
        # Copy hourly-specific results if they exist
        for filename in hourly_files:
            source = hourly_dir / filename
            if source.exists():
                target = self.result_dir / filename
                target.write_bytes(source.read_bytes())
                print(f"Imported hourly-specific computational result: {source}")
            else:
                print(f"Hourly-specific result not found: {source}")

        # Fall back to generic parallelization results for compatibility
        existing_dir = Path("reports/parallelization_experiment")

        for filename in [
            "parallelization_performance_table.csv",
            "fixed_budget_results.csv",
        ]:
            source = existing_dir / filename

            if source.exists():
                target = self.result_dir / filename
                target.write_bytes(source.read_bytes())
                print(f"Imported generic computational result: {source}")
            else:
                print(f"Not found; no result imported: {source}")

    # -----------------------------------------------------------------------
    # Run
    # -----------------------------------------------------------------------

    def run(self):

        np.random.seed(self.cfg.random_seed)

        print("\n" + "=" * 80)
        print("AUTHORITATIVE MASTER'S THESIS HMM EXPERIMENT - HOURLY DATA")
        print("=" * 80)

        # 1. Data
        asset_data = self.load_data()

        # 2. Split
        train_data, val_data, test_data = self.create_split(asset_data)

        # 3. Data integrity report
        self.generate_data_integrity_report(
            asset_data, train_data, val_data, test_data
        )

        # 4. Training-only standardisation
        log_mean, log_std = self.fit_standardizer(train_data)

        train_scaled = self.transform_data(
            train_data, log_mean, log_std
        )
        val_scaled = self.transform_data(
            val_data, log_mean, log_std
        )
        test_scaled = self.transform_data(
            test_data, log_mean, log_std
        )

        self._training_observation_count = sum(
            len(train_scaled[a]) for a in self.assets
        )

        # 5. Model selection
        selected, selection_df = self.run_model_selection(
            train_scaled,
            val_scaled,
            log_mean,
            log_std,
        )

        if not np.isfinite(selected["validation_RMSE"]):
            raise RuntimeError(
                "Selected model has a non-finite validation RMSE."
            )

        # 6. BIC audit
        self.create_bic_audit(selection_df)

        # 7. Final refit on train + validation
        final_model = self.refit_final_model(
            train_scaled,
            val_scaled,
            selected,
        )

        # 8. Final untouched test forecasting
        test_metrics = self.evaluate_test(
            final_model,
            train_scaled,
            val_scaled,
            test_scaled,
            test_data,
            log_mean,
            log_std,
        )

        # 9. Regime analysis
        regime_df = self.analyze_regimes(
            final_model,
            train_scaled,
            train_data,
            log_mean,
            log_std,
        )

        # 10. Computational experiments are imported, not fabricated/rerun.
        self.copy_existing_computational_results()

        # 11. Final metadata
        metadata = {
            "protocol": {
                "assets": self.assets,
                "data_frequency": "hourly",
                "granularity_seconds": self.cfg.granularity,
                "split": "60/20/20 chronological",
                "states": list(self.cfg.state_range),
                "covariance_types": list(self.cfg.covariance_types),
                "restarts": self.cfg.n_restarts,
                "max_iterations": self.cfg.n_iter,
                "standardisation": "training data only",
                "selection_primary": "minimum training-set BIC within the predefined candidate set",
                "validation_metrics": "one-step-ahead RMSE and MAE on validation data",
                "information_criteria": "training-set AIC/BIC",
                "final_refit": "training + validation",
                "test_usage": "final out-of-sample evaluation only",
                "forecast": (
                    "filtered state probabilities -> transition matrix "
                    "-> expected next-period log return"
                ),
                "mape": "not used because log-return target can approach zero",
                "dm_benchmark": "random-walk/no-change return forecast",
            },
            "selected_model": selected,
            "test_metrics": test_metrics.to_dict(orient="records"),
            "regime_states": regime_df.to_dict(orient="records"),
        }

        # Remove non-serialisable values.
        metadata["selected_model"].pop("model", None)

        with open(
            self.result_dir / "experiment_metadata.json",
            "w",
        ) as f:
            json.dump(metadata, f, indent=2, default=str)

        print("\n" + "=" * 80)
        print("EXPERIMENT COMPLETE")
        print("=" * 80)
        print(f"Results: {self.output_dir}")
        print("\nKey files:")
        print("  model_selection_all_restarts.csv")
        print("  model_selection_summary.csv")
        print("  bic_audit.csv")
        print("  selected_model.json")
        print("  final_forecasting_metrics.csv")
        print("  *_test_forecasts.csv")
        print("  state_characteristics.csv")
        print("  transition_matrix.csv")
        print("  experiment_metadata.json")


# ---------------------------------------------------------------------------
# Timing Instrumentation
# ---------------------------------------------------------------------------

class TimingInstrument:
    """Comprehensive timing instrumentation for experiment phases."""
    
    def __init__(self):
        self.timings: Dict[str, float] = {}
        self.start_times: Dict[str, float] = {}
    
    def start(self, phase: str):
        """Start timing a phase."""
        self.start_times[phase] = time.time()
    
    def end(self, phase: str) -> float:
        """End timing a phase and return elapsed time."""
        if phase in self.start_times:
            elapsed = time.time() - self.start_times[phase]
            self.timings[phase] = elapsed
            del self.start_times[phase]
            return elapsed
        return 0.0
    
    def save_to_json(self, output_path: Path):
        """Save all timings to JSON file."""
        with open(output_path, 'w') as f:
            json.dump(self.timings, f, indent=2)
    
    def print_summary(self):
        """Print timing summary."""
        print("\n" + "=" * 80)
        print("EXPERIMENT TIMING SUMMARY")
        print("=" * 80)
        for phase, elapsed in sorted(self.timings.items()):
            print(f"{phase:40s}: {elapsed:8.2f}s")
        print("=" * 80)


# ---------------------------------------------------------------------------
# Trading Backtest
# ---------------------------------------------------------------------------

def run_trading_backtest(experiment, timing: TimingInstrument):
    """Run trading backtest using test forecasts."""
    if not experiment.cfg.enable_trading_backtest:
        print("Trading backtest disabled in configuration")
        return None
    
    print("\n" + "=" * 80)
    print("TRADING BACKTEST")
    print("=" * 80)
    
    timing.start("trading_backtest")
    
    trading_dir = experiment.output_dir / "trading"
    trading_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Load test forecasts
        all_rows = []
        summaries = []
        
        for asset in experiment.assets:
            forecast_file = experiment.forecast_dir / f"{asset}_test_forecasts.csv"
            if not forecast_file.exists():
                print(f"⚠️ Forecast file not found: {forecast_file}")
                continue
            
            forecast = pd.read_csv(forecast_file)
            
            # Trading logic
            df = forecast.copy()
            df["date"] = pd.to_datetime(df["date"], utc=True)
            df = df.sort_values("date").reset_index(drop=True)
            
            df["actual_return"] = pd.to_numeric(df["actual_return"], errors="coerce")
            df["predicted_return"] = pd.to_numeric(df["predicted_return"], errors="coerce")
            df = df.dropna(subset=["actual_return", "predicted_return"]).reset_index(drop=True)
            
            if df.empty:
                print(f"⚠️ No usable forecasts for {asset}")
                continue
            
            # Convert to simple returns
            df["asset_simple_return"] = np.expm1(df["actual_return"])
            
            # Position: based on regime classification (same methodology as daily experiment)
            # Decode state from filtered probabilities (argmax)
            prob_cols = [col for col in df.columns if col.startswith('filtered_prob_state_')]
            df["predicted_state"] = df[prob_cols].idxmax(axis=1).str.replace('filtered_prob_state_', '').astype(int)
            
            # Load state characteristics to identify bull/bear/neutral regimes
            state_char_file = experiment.regime_dir / "state_characteristics.csv"
            if state_char_file.exists():
                state_char = pd.read_csv(state_char_file)
                # Identify bull regimes (positive mean return)
                bull_states = state_char[state_char['mean_log_return'] > 0]['state'].tolist()
                # Bear/neutral regimes (negative or near-zero return)
                bear_states = state_char[state_char['mean_log_return'] <= 0]['state'].tolist()
                
                # Map regime state to position (same as daily: bull=LONG, bear/neutral=FLAT)
                def map_state_to_position(state):
                    return 1.0 if state in bull_states else 0.0
                
                df["position"] = df["predicted_state"].apply(map_state_to_position)

                # ENFORCE SIGNAL LAG: Use t-1 regime for t position (same as daily experiment)
                df["position"] = df["position"].shift(1).fillna(0.0)

                # ENFORCE MINIMUM HOLDING PERIOD: Prevent excessive trading
                # Hold position for minimum periods after each trade
                min_hold = experiment.cfg.min_holding_periods
                if min_hold > 0:
                    df["last_trade_idx"] = None
                    df["effective_position"] = df["position"].copy()
                    
                    for i in range(1, len(df)):
                        # If position changed
                        if df["position"].iloc[i] != df["position"].iloc[i-1]:
                            df["last_trade_idx"].iloc[i] = i
                        else:
                            df["last_trade_idx"].iloc[i] = df["last_trade_idx"].iloc[i-1]
                    
                    # Ensure last_trade_idx is properly set for first row
                    df["last_trade_idx"].iloc[0] = 0
                    
                    # Enforce minimum holding: if within min_hold periods of last trade, keep previous position
                    for i in range(1, len(df)):
                        if df["last_trade_idx"].iloc[i] is not None:
                            periods_since_trade = i - df["last_trade_idx"].iloc[i]
                            if periods_since_trade < min_hold:
                                df["effective_position"].iloc[i] = df["effective_position"].iloc[i-1]
                    
                    df["position"] = df["effective_position"]
                    df = df.drop(columns=["last_trade_idx", "effective_position"], errors="ignore")
            else:
                # State characteristics MUST be available for regime-based strategy
                raise FileNotFoundError(
                    f"State characteristics file not found: {state_char_file}. "
                    "Regime-based trading strategy requires state characteristics to map states to positions."
                )
            
            # Turnover and costs
            df["turnover"] = df["position"].diff().abs().fillna(df["position"].abs())
            total_cost_bps = experiment.cfg.transaction_fee_bps + experiment.cfg.slippage_bps
            cost_rate = total_cost_bps / 10_000.0
            df["transaction_cost"] = df["turnover"] * cost_rate
            
            # Strategy returns
            df["strategy_gross_return"] = df["position"] * df["asset_simple_return"]
            df["strategy_net_return"] = df["strategy_gross_return"] - df["transaction_cost"]
            df["buy_hold_return"] = df["asset_simple_return"]
            
            # Equity curves
            df["strategy_equity"] = (1.0 + df["strategy_net_return"]).cumprod()
            df["buy_hold_equity"] = (1.0 + df["buy_hold_return"]).cumprod()
            
            # Calculate metrics
            strategy_returns = df["strategy_net_return"]
            bh_returns = df["buy_hold_return"]
            strategy_gross_returns = df["strategy_gross_return"]  # Before costs

            strategy_total = float(df["strategy_equity"].iloc[-1] - 1.0)
            bh_total = float(df["buy_hold_equity"].iloc[-1] - 1.0)
            strategy_gross_total = float((1.0 + strategy_gross_returns).cumprod().iloc[-1] - 1.0)  # Gross return before costs
            
            # Annualization (8760 hours per year for crypto)
            hours_per_year = 8760
            years = len(df) / hours_per_year
            strategy_annual = float(df["strategy_equity"].iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else np.nan
            bh_annual = float(df["buy_hold_equity"].iloc[-1] ** (1.0 / years) - 1.0) if years > 0 else np.nan
            
            # Risk metrics
            def max_drawdown(equity):
                running_max = equity.cummax()
                return float((equity / running_max - 1.0).min())
            
            def sharpe_ratio(returns):
                std = float(returns.std(ddof=1))
                if std <= 0 or not np.isfinite(std):
                    return np.nan
                return float(returns.mean() / std * np.sqrt(hours_per_year))
            
            active_hours = int((df["position"] != 0).sum())
            trades = int((df["turnover"] > 0).sum())
            
            summary = {
                "asset": asset,
                "test_observations": int(len(df)),
                "test_start": str(df["date"].iloc[0]),
                "test_end": str(df["date"].iloc[-1]),
                "strategy": "regime-based (bull=LONG, bear/neutral=FLAT) using frozen state labels",
                "signal_threshold": experiment.cfg.signal_threshold,
                "min_holding_periods": experiment.cfg.min_holding_periods,
                "transaction_fee_bps": experiment.cfg.transaction_fee_bps,
                "slippage_bps": experiment.cfg.slippage_bps,
                "total_cost_bps": total_cost_bps,
                "strategy_gross_return_pct": strategy_gross_total * 100.0,  # Before costs
                "strategy_net_return_pct": strategy_total * 100.0,  # After costs
                "buy_hold_total_return_pct": bh_total * 100.0,
                "strategy_annualized_return_pct": strategy_annual * 100.0,
                "buy_hold_annualized_return_pct": bh_annual * 100.0,
                "excess_total_return_pct": (strategy_total - bh_total) * 100.0,
                "strategy_sharpe": sharpe_ratio(strategy_returns),
                "buy_hold_sharpe": sharpe_ratio(bh_returns),
                "strategy_max_drawdown_pct": max_drawdown(df["strategy_equity"]) * 100.0,
                "buy_hold_max_drawdown_pct": max_drawdown(df["buy_hold_equity"]) * 100.0,
                "trades": trades,
                "active_hours": active_hours,
                "exposure_pct": 100.0 * active_hours / len(df) if len(df) else np.nan,
                "turnover_total": float(df["turnover"].sum()),
                "transaction_cost_total_pct": float(df["transaction_cost"].sum()) * 100.0,
            }
            
            # Save backtest data
            df["asset"] = asset
            df.to_csv(trading_dir / f"{asset}_trading_backtest.csv", index=False)
            
            all_rows.append(df)
            summaries.append(summary)
            
            print(f"\n{asset}:")
            print(f"  Strategy gross return (before costs): {summary['strategy_gross_return_pct']:.2f}%")
            print(f"  Strategy net return (after costs):  {summary['strategy_net_return_pct']:.2f}%")
            print(f"  Transaction costs:                 {summary['transaction_cost_total_pct']:.2f}%")
            print(f"  Buy & hold:                        {summary['buy_hold_total_return_pct']:.2f}%")
            print(f"  Excess return (net):               {summary['excess_total_return_pct']:.2f} pp")
            print(f"  Strategy Sharpe:                  {summary['strategy_sharpe']:.4f}")
            print(f"  Trades:                           {summary['trades']}")
        
        # Save summary
        if summaries:
            summary_df = pd.DataFrame(summaries)
            summary_df.to_csv(trading_dir / "trading_performance_summary.csv", index=False)
            
            all_backtests = pd.concat(all_rows, ignore_index=True)
            all_backtests.to_csv(trading_dir / "all_assets_trading_backtest.csv", index=False)
            
            # Save config
            config = {
                "strategy": "regime-based (bull=LONG, bear/neutral=FLAT)",
                "signal_threshold": experiment.cfg.signal_threshold,
                "min_holding_periods": experiment.cfg.min_holding_periods,
                "transaction_fee_bps": experiment.cfg.transaction_fee_bps,
                "slippage_bps": experiment.cfg.slippage_bps,
                "total_cost_bps": total_cost_bps,
                "data_frequency": "hourly",
            }
            with open(trading_dir / "trading_config.json", 'w') as f:
                json.dump(config, f, indent=2)
            
            print(f"\n✅ Trading backtest results saved to: {trading_dir}")
            print(summary_df.to_string(index=False))
        
        timing.end("trading_backtest")
        return summary_df if summaries else None
        
    except Exception as e:
        print(f"⚠️ Trading backtest failed: {e}")
        timing.end("trading_backtest")
        return None


# ---------------------------------------------------------------------------
# Parallelization Benchmark
# ---------------------------------------------------------------------------

def run_parallelization_benchmark(experiment, timing: TimingInstrument):
    """Run actual parallelization benchmark using real experiment data."""
    if not experiment.cfg.enable_parallelization_benchmark:
        print("Parallelization benchmark disabled in configuration")
        return None
    
    print("\n" + "=" * 80)
    print("PARALLELIZATION BENCHMARK - HOURLY DATA")
    print("=" * 80)
    print("Testing CPU scaling with actual hourly experiment data...")
    
    benchmark_results = {
        "cpu_scaling": [],
        "search_expansion": [],
        "metadata": {
            "data_frequency": "hourly",
            "total_training_observations": 0,
            "configurations": len(experiment.cfg.state_range) * len(experiment.cfg.covariance_types),
            "restarts_per_config": experiment.cfg.n_restarts,
        }
    }
    
    try:
        timing.start("parallelization_benchmark")
        
        # Load training data for benchmarking
        train_data = {}
        for asset in experiment.assets:
            df = fetch_coinbase_candles(
                product_id=asset,
                start_iso=experiment.cfg.start_date,
                end_iso=experiment.cfg.end_date,
                granularity=experiment.cfg.granularity,
                max_points=300,
                pause=0.2,
            )
            
            df = df.copy()
            df.index = pd.to_datetime(df.index, utc=True)
            df = df.sort_index()
            df["log_return"] = np.log(df["close"] / df["close"].shift(1))
            df["range_pct"] = (df["high"] - df["low"]) / df["close"]
            df["vol_change"] = df["volume"].pct_change()
            df["rolling_vol"] = df["log_return"].rolling(window=experiment.cfg.rolling_vol_window).std()
            df = df.dropna(subset=experiment.FEATURE_COLS).copy()
            
            n = len(df)
            train_end = int(n * experiment.cfg.train_fraction)
            train_data[asset] = df.iloc[:train_end].copy()
        
        X_train = np.vstack([
            train_data[a][experiment.FEATURE_COLS].to_numpy(dtype=float)
            for a in experiment.assets
        ])
        train_lengths = [len(train_data[a]) for a in experiment.assets]
        
        benchmark_results["metadata"]["total_training_observations"] = X_train.shape[0]
        print(f"Benchmark data loaded: {X_train.shape[0]} total observations")
        
        # Generate full search space if enabled
        if experiment.cfg.benchmark_full_search:
            all_configs = []
            restart_base = 42
            for n_states in experiment.cfg.state_range:
                for cov_type in experiment.cfg.covariance_types:
                    for restart in range(experiment.cfg.n_restarts):
                        all_configs.append((n_states, cov_type, restart_base + restart))
            print(f"Full search space: {len(all_configs)} configurations (20 configs × 5 restarts)")
        else:
            # Minimal test configs
            all_configs = list(experiment.cfg.benchmark_configs)
            print(f"Test search space: {len(all_configs)} configurations")
        
        # CPU Scaling Benchmark
        print("\nCPU Scaling Benchmark...")
        
        sequential_time = None
        
        for n_workers in experiment.cfg.benchmark_workers:
            print(f"  Testing {n_workers} workers...")
            worker_start = time.time()
            
            successful_fits = 0
            total_fits = 0
            
            def fit_single_benchmark(n_states, cov_type, seed, X, lengths, n_iter, tol):
                """Simple wrapper function for parallel execution."""
                try:
                    import warnings
                    warnings.filterwarnings("ignore")
                    from hmmlearn.hmm import GaussianHMM
                    
                    model = GaussianHMM(
                        n_components=n_states,
                        covariance_type=cov_type,
                        n_iter=n_iter,
                        tol=tol,
                        random_state=seed,
                        init_params="stmc",
                    )
                    
                    model.fit(X, lengths=lengths)
                    
                    if not np.all(np.isfinite(model.means_)):
                        return 0
                    if not np.all(np.isfinite(model.transmat_)):
                        return 0
                    if not np.isfinite(model.score(X, lengths=lengths)):
                        return 0
                        
                    return 1
                except Exception:
                    return 0
            
            if n_workers == 1:
                # Sequential execution
                for n_states, cov_type, seed in all_configs:
                    result = fit_single_benchmark(
                        n_states, cov_type, seed, X_train, train_lengths,
                        experiment.cfg.n_iter, experiment.cfg.tol
                    )
                    successful_fits += result
                    total_fits += 1
            else:
                # Parallel execution with error handling
                try:
                    with Parallel(n_jobs=n_workers, verbose=0, pre_dispatch='2*n_jobs') as parallel:
                        results = parallel(
                            delayed(fit_single_benchmark)(
                                n_states, cov_type, seed, X_train, train_lengths,
                                experiment.cfg.n_iter, experiment.cfg.tol
                            )
                            for n_states, cov_type, seed in all_configs
                        )
                        successful_fits = sum(results)
                        total_fits = len(results)
                except Exception as e:
                    print(f"    ⚠️ Parallel execution failed: {e}")
                    print(f"    Falling back to sequential execution for {n_workers} workers test")
                    # Fallback to sequential for this worker count
                    for n_states, cov_type, seed in all_configs:
                        result = fit_single_benchmark(
                            n_states, cov_type, seed, X_train, train_lengths,
                            experiment.cfg.n_iter, experiment.cfg.tol
                        )
                        successful_fits += result
                        total_fits += 1
            
            worker_elapsed = time.time() - worker_start
            
            if n_workers == 1:
                sequential_time = worker_elapsed
            
            if sequential_time and n_workers > 1:
                speedup = sequential_time / worker_elapsed if worker_elapsed > 0 else 0
                efficiency = (speedup / n_workers) * 100 if n_workers > 0 else 0
            else:
                speedup = 1.0 if n_workers == 1 else None
                efficiency = 100.0 if n_workers == 1 else None
            
            benchmark_results["cpu_scaling"].append({
                "workers": n_workers,
                "runtime_seconds": worker_elapsed,
                "total_fits": total_fits,
                "successful_fits": successful_fits,
                "fits_per_second": successful_fits / worker_elapsed if worker_elapsed > 0 else 0,
                "speedup": speedup if speedup is not None else np.nan,
                "efficiency": efficiency if efficiency is not None else np.nan
            })
            
            print(f"    Runtime: {worker_elapsed:.2f}s, Fits: {successful_fits}/{total_fits}")
            if speedup is not None and efficiency is not None:
                print(f"    Speedup: {speedup:.2f}x, Efficiency: {efficiency:.1f}%")
            elif speedup is not None:
                print(f"    Speedup: {speedup:.2f}x")
        
        # Search Expansion Estimation
        print("\nSearch Expansion Analysis...")
        
        # Use actual configuration count from benchmark
        sequential_configs = len(all_configs)
        print(f"Sequential configurations: {sequential_configs}")
        
        if len(benchmark_results["cpu_scaling"]) > 0:
            worker_4_results = next((r for r in benchmark_results["cpu_scaling"] if r["workers"] == 4), None)
            if not worker_4_results and len(benchmark_results["cpu_scaling"]) > 0:
                worker_4_results = benchmark_results["cpu_scaling"][0]
            
            if worker_4_results:
                fits_per_second = worker_4_results["fits_per_second"]
                fits_per_minute = fits_per_second * 60
                
                for budget_min in [0, 1, 2, 5]:
                    if budget_min == 0:
                        parallel_fits = sequential_configs
                    else:
                        parallel_fits = int(fits_per_minute * 4 * budget_min)
                        parallel_fits = min(parallel_fits, sequential_configs * 10)
                    
                    search_expansion = parallel_fits / sequential_configs
                    speedup = search_expansion
                    efficiency = (speedup / 4) * 100
                    
                    benchmark_results["search_expansion"].append({
                        "budget_minutes": budget_min,
                        "sequential_configs": sequential_configs,
                        "parallel_total_fits": parallel_fits,
                        "parallel_restarts_per_config": parallel_fits // sequential_configs,
                        "search_expansion_factor": f"{search_expansion:.1f}x",
                        "model_fit_speedup": speedup if speedup is not None else np.nan,
                        "efficiency_percent": efficiency if efficiency is not None else np.nan
                    })
        
        # Save results
        trading_dir = experiment.output_dir / "trading"
        
        if benchmark_results["cpu_scaling"]:
            cpu_df = pd.DataFrame(benchmark_results["cpu_scaling"])
            # Convert None to NaN for proper CSV output
            cpu_df = cpu_df.replace({None: np.nan})
            cpu_df.to_csv(trading_dir / "cpu_scaling_results.csv", index=False)
            cpu_df.to_csv(experiment.result_dir / "hourly_cpu_scaling_results.csv", index=False)
            print(f"✅ CPU scaling results saved")
            print(cpu_df.to_string(index=False))
        
        if benchmark_results["search_expansion"]:
            search_df = pd.DataFrame(benchmark_results["search_expansion"])
            # Convert None to NaN for proper CSV output
            search_df = search_df.replace({None: np.nan})
            search_df.to_csv(trading_dir / "search_expansion_results.csv", index=False)
            search_df.to_csv(experiment.result_dir / "hourly_search_expansion.csv", index=False)
            print(f"✅ Search expansion results saved")
            print(search_df.to_string(index=False))
        
        # Generate parallelization performance table in daily format
        if benchmark_results["cpu_scaling"] and benchmark_results["search_expansion"]:
            perf_data = []
            sequential_configs = benchmark_results["search_expansion"][0]["sequential_configs"]
            for search_row in benchmark_results["search_expansion"]:
                perf_data.append({
                    "Budget (min)": search_row["budget_minutes"],
                    "Workers": 4,
                    "Sequential Configs": sequential_configs,
                    "Parallel Model Fits": search_row["parallel_total_fits"],
                    "Search Expansion Factor": search_row["search_expansion_factor"],
                    "Model-Fit Speedup (times)": search_row["model_fit_speedup"] if search_row["model_fit_speedup"] is not None else np.nan,
                    "Efficiency (%)": search_row["efficiency_percent"] if search_row["efficiency_percent"] is not None else np.nan
                })
            
            perf_df = pd.DataFrame(perf_data)
            # Convert None to NaN for proper CSV output
            perf_df = perf_df.replace({None: np.nan})
            perf_df.to_csv(experiment.result_dir / "parallelization_performance_table.csv", index=False)
            perf_df.to_csv(trading_dir / "parallelization_performance_table.csv", index=False)
            print(f"✅ Parallelization performance table saved")
        
        # Generate fixed budget results in daily format
        if benchmark_results["cpu_scaling"]:
            fixed_data = []
            sequential_configs = len(all_configs)
            for row in benchmark_results["cpu_scaling"]:
                if row["workers"] == 4:
                    fits_per_min = row["fits_per_second"] * 60
                    for budget_min in [0, 1, 2, 5]:
                        if budget_min == 0:
                            parallel_fits = sequential_configs
                        else:
                            parallel_fits = int(fits_per_min * 4 * budget_min)
                            parallel_fits = min(parallel_fits, sequential_configs * 10)
                        
                        fixed_data.append({
                            "Budget (min)": budget_min,
                            "Workers": 4,
                            "Base Configs": sequential_configs,
                            "Total Model Fits": parallel_fits,
                            "Restarts per Config": parallel_fits // sequential_configs,
                            "BIC (min)": np.nan,
                            "Runtime (min)": budget_min if budget_min > 0 else row["runtime_seconds"] / 60,
                            "Speedup": parallel_fits / sequential_configs if budget_min > 0 else 1.0,
                            "Efficiency (%)": (parallel_fits / sequential_configs / 4) * 100 if budget_min > 0 else 100.0
                        })
            
            fixed_df = pd.DataFrame(fixed_data)
            # Convert None to NaN for proper CSV output
            fixed_df = fixed_df.replace({None: np.nan})
            fixed_df.to_csv(experiment.result_dir / "fixed_budget_results.csv", index=False)
            fixed_df.to_csv(trading_dir / "fixed_budget_results.csv", index=False)
            print(f"✅ Fixed budget results saved")
        
        timing.end("parallelization_benchmark")
        print("✅ Parallelization benchmark complete")
        
    except Exception as e:
        print(f"⚠️ Benchmark failed: {e}")
        timing.end("parallelization_benchmark")
    
    return benchmark_results


def generate_forecasting_trading_graph(experiment):
    """Generate forecasting and trading performance by asset graph."""
    # Load forecasting metrics
    forecast_file = experiment.result_dir / "final_forecasting_metrics.csv"
    if not forecast_file.exists():
        print(f"⚠️ Forecasting metrics not found: {forecast_file}")
        return None

    forecast_df = pd.read_csv(forecast_file)

    # Load trading performance
    trading_file = experiment.output_dir / "trading" / "trading_performance_summary.csv"
    if not trading_file.exists():
        print(f"⚠️ Trading performance not found: {trading_file}")
        return None

    trading_df = pd.read_csv(trading_file)

    # Create output directory
    reporting_dir = experiment.output_dir / "thesis_reporting"
    reporting_dir.mkdir(parents=True, exist_ok=True)

    # Merge data - use strategy_net_return_pct if available, otherwise strategy_total_return_pct
    if 'strategy_net_return_pct' in trading_df.columns:
        merged_df = forecast_df.merge(trading_df[['asset', 'strategy_net_return_pct', 'buy_hold_total_return_pct']], on='asset')
        merged_df = merged_df.rename(columns={'strategy_net_return_pct': 'strategy_return_pct'})
    else:
        merged_df = forecast_df.merge(trading_df[['asset', 'strategy_total_return_pct', 'buy_hold_total_return_pct']], on='asset')
        merged_df = merged_df.rename(columns={'strategy_total_return_pct': 'strategy_return_pct'})

    # Create figure with thesis-style colors
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Forecasting performance (NRMSE and directional hit ratio)
    x = np.arange(len(merged_df))
    width = 0.35

    ax1.bar(x - width/2, merged_df['NRMSE'], width, label='NRMSE', color='#1f77b4', alpha=0.8)
    ax1.bar(x + width/2, merged_df['directional_hit_ratio'], width, label='Directional Hit Ratio', color='#ff7f0e', alpha=0.8)
    ax1.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Random Walk Baseline (NRMSE)')
    ax1.axhline(y=0.5, color='gray', linestyle=':', alpha=0.5, label='Random Guess (Directional)')
    ax1.set_xlabel('Asset')
    ax1.set_ylabel('Metric Value')
    ax1.set_title('Forecasting Performance by Asset')
    ax1.set_xticks(x)
    ax1.set_xticklabels(merged_df['asset'])
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)

    # Plot 2: Trading performance (no excess return)
    x = np.arange(len(merged_df))
    width = 0.35

    bars1 = ax2.bar(x - width/2, merged_df['strategy_return_pct'], width, label='Strategy Return', color='#ff7f0e', alpha=0.7)
    bars2 = ax2.bar(x + width/2, merged_df['buy_hold_total_return_pct'], width, label='Buy & Hold', color='#1f77b4', alpha=0.7)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax2.set_xlabel('Asset')
    ax2.set_ylabel('Return (%)')
    ax2.set_title('Trading Performance by Asset')
    ax2.set_xticks(x)
    ax2.set_xticklabels(merged_df['asset'])
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)

    # Add percentage labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom' if height >= 0 else 'top', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom' if height >= 0 else 'top', fontsize=9)

    plt.tight_layout()

    # Save figure
    output_file = reporting_dir / "hourly_forecasting_and_trading_performance_by_asset.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Saved forecasting and trading performance graph to {output_file}")
    return output_file


def generate_equity_curves(experiment):
    """Generate equity curves for strategy vs buy & hold."""
    trading_dir = experiment.output_dir / "trading"
    reporting_dir = experiment.output_dir / "thesis_reporting"
    reporting_dir.mkdir(parents=True, exist_ok=True)

    assets = experiment.cfg.assets
    fig, axes = plt.subplots(len(assets), 1, figsize=(10, 4 * len(assets)))

    if len(assets) == 1:
        axes = [axes]

    colors = {'BTC-USD': '#f7931a', 'ETH-USD': '#627eea', 'LTC-USD': '#345d9d'}

    for idx, asset in enumerate(assets):
        backtest_file = trading_dir / f"{asset}_trading_backtest.csv"
        if not backtest_file.exists():
            print(f"⚠️ Backtest file not found: {backtest_file}")
            continue

        df = pd.read_csv(backtest_file)
        df['date'] = pd.to_datetime(df['date'], utc=True)

        ax = axes[idx]
        ax.plot(df['date'], df['strategy_equity'], label='HMM Strategy', 
                linewidth=2, color='#ff7f0e', alpha=0.8)
        ax.plot(df['date'], df['buy_hold_equity'], label='Buy & Hold', 
                linewidth=2, color='#1f77b4', linestyle='--', alpha=0.7)
        ax.set_ylabel('Cumulative Return')
        ax.set_title(f'{asset} - HMM Strategy vs Buy & Hold')
        ax.legend()
        ax.grid(alpha=0.3)
        ax.set_xlabel('Date')

    plt.tight_layout()

    output_file = reporting_dir / "hourly_hmm_vs_buy_and_hold_equity_curves.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Saved equity curves to {output_file}")
    return output_file


def generate_bic_heatmap(experiment):
    """Generate BIC heatmap across HMM search space with user-friendly colors."""
    model_selection_file = experiment.result_dir / "model_selection_summary.csv"
    if not model_selection_file.exists():
        print(f"⚠️ Model selection file not found: {model_selection_file}")
        return None

    df = pd.read_csv(model_selection_file)

    reporting_dir = experiment.output_dir / "thesis_reporting"
    reporting_dir.mkdir(parents=True, exist_ok=True)

    # Pivot for heatmap
    pivot_df = df.pivot(index='n_states', columns='covariance_type', values='BIC')

    # Reorder columns
    cov_order = ['full', 'diag', 'tied', 'spherical']
    pivot_df = pivot_df[cov_order]

    # Create heatmap with user-friendly colors (viridis colormap)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(pivot_df.values, cmap='viridis', aspect='auto')

    # Add text annotations
    for i in range(len(pivot_df)):
        for j in range(len(pivot_df.columns)):
            text = ax.text(j, i, f"{pivot_df.values[i, j]:.0f}",
                         ha="center", va="center", color="white", fontsize=9, fontweight='bold')

    ax.set_xticks(np.arange(len(pivot_df.columns)))
    ax.set_yticks(np.arange(len(pivot_df)))
    ax.set_xticklabels(pivot_df.columns)
    ax.set_yticklabels(pivot_df.index)
    ax.set_xlabel('Covariance Structure')
    ax.set_ylabel('Number of Hidden States')
    ax.set_title('BIC Across the Predefined HMM Search Space')

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('BIC')

    plt.tight_layout()

    output_file = reporting_dir / "hourly_model_selection_bic_heatmap.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Saved BIC heatmap to {output_file}")
    return output_file


def generate_search_expansion_graphs(experiment):
    """Generate search expansion and model fit throughput graphs."""
    search_file = experiment.result_dir / "search_expansion_results.csv"
    if not search_file.exists():
        print(f"⚠️ Search expansion results not found: {search_file}")
        return None

    search_df = pd.read_csv(search_file)

    reporting_dir = experiment.output_dir / "thesis_reporting"
    reporting_dir.mkdir(parents=True, exist_ok=True)

    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    budgets = search_df['budget_minutes'].values
    sequential_configs = search_df['sequential_configs'].values
    parallel_fits = search_df['parallel_total_fits'].values
    expansion_factor = search_df['search_expansion_factor'].values

    # Subplot 1: Budget vs Number of Model Fits
    ax1.plot(budgets, sequential_configs, 'o-', linewidth=2, markersize=8, 
             color='#7f7f7f', label='Sequential (100 unique configs)')
    ax1.plot(budgets, parallel_fits, 'o-', linewidth=2, markersize=8, 
             color='#1f77b4', label='Parallel (with restarts)')
    
    ax1.set_xlabel('Computational Budget (minutes)', fontsize=12)
    ax1.set_ylabel('Number of Model Fits', fontsize=12)
    ax1.set_title('Model-Fit Throughput vs Time Budget', fontsize=12, fontweight='bold')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(budgets)
    
    # Annotate with fit counts
    for i, (b, s, p) in enumerate(zip(budgets, sequential_configs, parallel_fits)):
        ax1.annotate(f'Seq: {s}\nPar: {p}', 
                   xy=(b, p), 
                   xytext=(0, 10), 
                   textcoords='offset points',
                   fontsize=8,
                   ha='center')

    # Subplot 2: Budget vs Model-Fit Expansion Factor
    ax2.plot(budgets, expansion_factor, 'o-', linewidth=2, markersize=8, 
             color='#d62728', label='Model-Fit Expansion Factor')
    
    ax2.set_xlabel('Computational Budget (minutes)', fontsize=12)
    ax2.set_ylabel('Model-Fit Expansion Factor (×)', fontsize=12)
    ax2.set_title('Model-Fit Expansion vs Time Budget', fontsize=12, fontweight='bold')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(budgets)
    
    # Annotate with expansion factors
    for i, (b, e) in enumerate(zip(budgets, expansion_factor)):
        ax2.annotate(f'{e:.0f}×', 
                   xy=(b, e), 
                   xytext=(0, 10), 
                   textcoords='offset points',
                   fontsize=8,
                   ha='center')

    plt.tight_layout()

    output_file = reporting_dir / "hourly_search_expansion_and_model_fit_graphs.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✅ Saved search expansion graphs to {output_file}")
    return output_file


def generate_thesis_tables(experiment):
    """Generate all thesis-ready tables in CSV format."""
    reporting_dir = experiment.output_dir / "thesis_reporting"
    reporting_dir.mkdir(parents=True, exist_ok=True)

    files_generated = []

    # 1. HMM hyperparameter optimization result comparison (complete search space)
    model_all_file = experiment.result_dir / "model_selection_all_restarts.csv"
    if model_all_file.exists():
        model_all_df = pd.read_csv(model_all_file)
        
        # Select and rename columns to match original format
        thesis_cols = ['n_states', 'covariance_type', 'restart', 'validation_RMSE', 
                      'validation_MAE', 'AIC', 'BIC', 'n_parameters', 'converged']
        thesis_df = model_all_df[thesis_cols].copy()
        thesis_df.columns = ['States', 'Covariance', 'Best restart', 'Validation RMSE',
                           'Validation MAE', 'AIC', 'BIC', 'Parameters', 'Converged']
        
        # Mark selected model (lowest BIC)
        min_bic_idx = thesis_df['BIC'].idxmin()
        thesis_df['Selected'] = False
        thesis_df.loc[min_bic_idx, 'Selected'] = True
        
        # Reorder columns
        thesis_df = thesis_df[['States', 'Covariance', 'Best restart', 'Validation RMSE',
                              'Validation MAE', 'AIC', 'BIC', 'Parameters', 'Converged', 'Selected']]
        
        output_file = reporting_dir / "hourly_hmm_hyperparameter_optimization_result_comparison.csv"
        thesis_df.to_csv(output_file, index=False)
        files_generated.append(output_file)
        print(f"✅ Saved HMM hyperparameter optimization table to {output_file}")

    # 2. Forecasting performance table
    forecast_file = experiment.result_dir / "final_forecasting_metrics.csv"
    if forecast_file.exists():
        forecast_df = pd.read_csv(forecast_file)
        
        output_file = reporting_dir / "hourly_forecasting_performance_table.csv"
        forecast_df.to_csv(output_file, index=False)
        files_generated.append(output_file)
        print(f"✅ Saved forecasting performance table to {output_file}")

    # 3. Trading performance table
    trading_file = experiment.output_dir / "trading" / "trading_performance_summary.csv"
    if trading_file.exists():
        trading_df = pd.read_csv(trading_file)
        
        thesis_cols = ['asset', 'strategy_gross_return_pct', 'buy_hold_total_return_pct', 
                      'excess_total_return_pct', 'strategy_sharpe', 'buy_hold_sharpe',
                      'trades', 'exposure_pct', 'transaction_cost_total_pct']
        thesis_df = trading_df[thesis_cols].copy()
        thesis_df.columns = ['Asset', 'HMM Return (%)', 'Buy-and-hold Return (%)',
                           'Excess Return (%)', 'HMM Sharpe', 'Buy-and-hold Sharpe',
                           'Trades', 'Exposure (%)', 'Costs (%)']
        
        output_file = reporting_dir / "hourly_trading_performance_thesis_table.csv"
        thesis_df.to_csv(output_file, index=False)
        files_generated.append(output_file)
        print(f"✅ Saved trading performance table to {output_file}")

    # 4. State characteristics table
    state_char_file = experiment.regime_dir / "state_characteristics.csv"
    if state_char_file.exists():
        state_df = pd.read_csv(state_char_file)
        
        output_file = reporting_dir / "hourly_state_characteristics_thesis_table.csv"
        state_df.to_csv(output_file, index=False)
        files_generated.append(output_file)
        print(f"✅ Saved state characteristics table to {output_file}")

    # 5. Transition matrix table
    trans_file = experiment.regime_dir / "transition_matrix.csv"
    if trans_file.exists():
        trans_df = pd.read_csv(trans_file, index_col=0)
        
        output_file = reporting_dir / "hourly_transition_matrix_table.csv"
        trans_df.to_csv(output_file)
        files_generated.append(output_file)
        print(f"✅ Saved transition matrix table to {output_file}")

    # 6. Model selection BIC table (summary)
    model_file = experiment.result_dir / "model_selection_summary.csv"
    if model_file.exists():
        model_df = pd.read_csv(model_file)
        model_df = model_df.sort_values('BIC')
        model_df['rank'] = range(1, len(model_df) + 1)
        
        thesis_cols = ['n_states', 'covariance_type', 'BIC', 'rank']
        thesis_df = model_df[thesis_cols].copy()
        thesis_df.columns = ['Hidden states', 'Covariance structure', 'BIC', 'Selection rank']
        
        output_file = reporting_dir / "hourly_model_selection_bic_table.csv"
        thesis_df.to_csv(output_file, index=False)
        files_generated.append(output_file)
        print(f"✅ Saved model selection BIC table to {output_file}")

    # 7. Search expansion table (hourly only)
    search_file = experiment.result_dir / "search_expansion_results.csv"
    if search_file.exists():
        search_df = pd.read_csv(search_file)
        
        thesis_cols = ['budget_minutes', 'sequential_configs', 'parallel_total_fits', 'search_expansion_factor']
        thesis_df = search_df[thesis_cols].copy()
        thesis_df.columns = ['Computational budget (min)', 'Sequential Unique Configurations', 
                           'Parallel Model Fits', 'Search Expansion Factor']
        
        output_file = reporting_dir / "hourly_search_expansion_table.csv"
        thesis_df.to_csv(output_file, index=False)
        files_generated.append(output_file)
        print(f"✅ Saved search expansion table to {output_file}")

    return files_generated


def main():
    # Initialize timing
    timing = TimingInstrument()
    timing.start("total_experiment_time")
    
    print("\n" + "=" * 80)
    print("AUTHORITATIVE MASTER'S THESIS EXPERIMENT - HOURLY DATA")
    print("=" * 80)
    print("Enhanced with trading backtest and parallelization benchmarking")
    print()
    
    # Run main experiment
    timing.start("hmm_experiment")
    experiment = HourlyThesisExperiment()
    experiment.run()
    timing.end("hmm_experiment")
    
    # Run trading backtest using existing forecasts
    if experiment.cfg.enable_trading_backtest:
        trading_results = run_trading_backtest(experiment, timing)
    
    # Run parallelization benchmark
    if experiment.cfg.enable_parallelization_benchmark:
        parallelization_results = run_parallelization_benchmark(experiment, timing)

    # Generate thesis reporting artifacts
    print("\n" + "=" * 80)
    print("GENERATING THESIS REPORTING ARTIFACTS")
    print("=" * 80)

    files_generated = []

    # Generate graphs
    graph1 = generate_forecasting_trading_graph(experiment)
    if graph1:
        files_generated.append(graph1)

    graph2 = generate_equity_curves(experiment)
    if graph2:
        files_generated.append(graph2)

    graph3 = generate_bic_heatmap(experiment)
    if graph3:
        files_generated.append(graph3)

    graph4 = generate_search_expansion_graphs(experiment)
    if graph4:
        files_generated.append(graph4)

    # Generate tables
    table_files = generate_thesis_tables(experiment)
    files_generated.extend(table_files)

    print("\n" + "=" * 80)
    print("THESIS REPORTING COMPLETE")
    print("=" * 80)
    print(f"\nFiles generated ({len(files_generated)}):")
    for f in files_generated:
        print(f"  - {f}")
    
    # Print timing summary
    timing.end("total_experiment_time")
    timing.print_summary()
    
    # Save timing data
    timing_file = experiment.output_dir / "experiment_timing.json"
    timing.save_to_json(timing_file)
    print(f"\n✅ Timing data saved to: {timing_file}")
    
    # Save benchmark metadata
    if parallelization_results:
        bench_meta_file = experiment.result_dir / "hourly_parallelization_summary.json"
        with open(bench_meta_file, 'w') as f:
            json.dump(parallelization_results["metadata"], f, indent=2)
        print(f"✅ Benchmark metadata saved to: {bench_meta_file}")
    
    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)
    print(f"Results: {experiment.output_dir}")


if __name__ == "__main__":
    main()
