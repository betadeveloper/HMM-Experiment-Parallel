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
    start_date: str = "2024-01-01T00:00:00Z"  # Shorter period for hourly data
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

    output_dir: str = "reports/authoritative_thesis_experiment_hourly"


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

        # Verify lengths before creating a common percentage split.
        lengths = {a: len(asset_data[a]) for a in self.assets}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                "Assets have different numbers of usable observations. "
                f"Lengths: {lengths}. The current thesis protocol requires "
                "equal-length aligned splits."
            )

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

            direction_hit = float(
                np.mean(np.sign(actuals) == np.sign(predictions))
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

        The files are only imported if they exist.
        """

        existing_dir = Path("reports/parallelization_experiment")

        for filename in [
            "parallelization_performance_table.csv",
            "fixed_budget_results.csv",
        ]:
            source = existing_dir / filename

            if source.exists():
                target = self.result_dir / filename
                target.write_bytes(source.read_bytes())
                print(f"Imported existing computational result: {source}")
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
            self.result_dir / "authoritative_experiment_metadata.json",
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
        print("  authoritative_experiment_metadata.json")


def main():
    experiment = HourlyThesisExperiment()
    experiment.run()


if __name__ == "__main__":
    main()
