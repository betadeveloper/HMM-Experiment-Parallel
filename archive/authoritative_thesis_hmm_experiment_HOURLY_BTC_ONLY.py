"""
BTC-USD Only Hourly HMM Experiment with Adjusted Minimum Holding Period

This is a modified version of the hourly experiment that:
- Runs only on BTC-USD
- Uses a 120-hour (5-day) minimum holding period to allow 10-30 trades
- Generates only the BTC-USD trading performance vs buy & hold graph
"""

import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from datetime import datetime
import time
import warnings

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import fetch_coinbase_candles

# Suppress numerical warnings
warnings.filterwarnings("ignore", message=".*overflow encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*divide by zero encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*Some rows of transmat_.*")


class HourlyBTCOnlyConfig:
    """Configuration for BTC-USD only hourly experiment."""
    
    # Data configuration
    assets = ("BTC-USD",)  # Only BTC-USD
    start_date: str = "2024-01-01T00:00:00Z"
    end_date: str = "2026-01-01T00:00:00Z"
    train_fraction: float = 0.60
    validation_fraction: float = 0.20

    rolling_vol_window: int = 24  # 24 hours = 1 day for hourly data
    granularity: int = 3600  # Hourly candles in seconds

    output_dir: str = "reports/authoritative_thesis_experiment_hourly_btc_only"
    
    # Trading backtest configuration
    enable_trading_backtest: bool = True
    transaction_fee_bps: float = 7.0  # Fee component
    slippage_bps: float = 3.0  # Slippage component
    signal_threshold: float = 0.0  # Not used in regime-based strategy
    min_holding_periods: int = 120  # 120 hours (5 days) - adjusted for 10-30 trades
    
    # HMM configuration
    state_range = (2, 3, 4, 5, 6)
    covariance_types = ("full", "diag", "tied", "spherical")
    n_restarts: int = 5
    n_iter: int = 300
    tol: float = 1e-4
    
    # Disable parallelization benchmark for this focused experiment
    enable_parallelization_benchmark: bool = False


class HourlyBTCOnlyExperiment:
    """BTC-USD only hourly HMM experiment."""
    
    def __init__(self, config: HourlyBTCOnlyConfig):
        self.cfg = config
        self.assets = config.assets
        self.FEATURE_COLS = [
            "log_return",
            "range_pct",
            "vol_change",
            "rolling_vol",
        ]
        
        # Create output directory
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Data
        self.train_data = {}
        self.val_data = {}
        self.test_data = {}
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.train_lengths = None
        self.val_lengths = None
        self.test_lengths = None
        
        # Selected model
        self.selected_model = None
        self.selected_config = None
    
    def load_data(self):
        """Load and split data."""
        print("\n" + "=" * 80)
        print("LOADING DATA")
        print("=" * 80)
        
        for asset in self.assets:
            print(f"Loading {asset}...")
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
            df["log_return"] = np.log(df["close"] / df["close"].shift(1))
            df["range_pct"] = (df["high"] - df["low"]) / df["close"]
            df["vol_change"] = df["volume"].pct_change()
            df["rolling_vol"] = df["log_return"].rolling(window=self.cfg.rolling_vol_window).std()
            df = df.dropna(subset=self.FEATURE_COLS).copy()
            
            n = len(df)
            train_end = int(n * self.cfg.train_fraction)
            val_end = int(n * (self.cfg.train_fraction + self.cfg.validation_fraction))
            
            self.train_data[asset] = df.iloc[:train_end].copy()
            self.val_data[asset] = df.iloc[train_end:val_end].copy()
            self.test_data[asset] = df.iloc[val_end:].copy()
            
            print(f"  {asset}: Train={len(self.train_data[asset])}, Val={len(self.val_data[asset])}, Test={len(self.test_data[asset])}")
        
        # Stack features
        self.X_train = np.vstack([
            self.train_data[a][self.FEATURE_COLS].to_numpy(dtype=float)
            for a in self.assets
        ])
        self.X_val = np.vstack([
            self.val_data[a][self.FEATURE_COLS].to_numpy(dtype=float)
            for a in self.assets
        ])
        self.X_test = np.vstack([
            self.test_data[a][self.FEATURE_COLS].to_numpy(dtype=float)
            for a in self.assets
        ])
        
        self.train_lengths = [len(self.train_data[a]) for a in self.assets]
        self.val_lengths = [len(self.val_data[a]) for a in self.assets]
        self.test_lengths = [len(self.test_data[a]) for a in self.assets]
        
        print(f"\nTotal observations: Train={self.X_train.shape[0]}, Val={self.X_val.shape[0]}, Test={self.X_test.shape[0]}")
    
    def fit_hmm(self, n_states, cov_type, seed, X, lengths, n_iter, tol):
        """Fit a single HMM model."""
        try:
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
            
            # Validate convergence
            if not np.all(np.isfinite(model.means_)):
                return None, None
            if not np.all(np.isfinite(model.transmat_)):
                return None, None
            if not np.isfinite(model.score(X, lengths=lengths)):
                return None, None
            
            bic = self.calculate_bic(model, X, lengths)
            return model, bic
        except Exception as e:
            return None, None
    
    def calculate_bic(self, model, X, lengths):
        """Calculate BIC for a model."""
        n_params = self.count_parameters(model)
        n_obs = np.sum(lengths)
        log_likelihood = model.score(X, lengths=lengths)
        bic = n_params * np.log(n_obs) - 2 * log_likelihood
        return bic
    
    def count_parameters(self, model):
        """Count free parameters in HMM."""
        n_states = model.n_components
        n_features = model.n_features
        
        # Transition matrix (n_states x n_states) - n_states-1 free parameters (rows sum to 1)
        trans_params = n_states * (n_states - 1)
        
        # Initial state distribution (n_states) - 1 free parameter (sums to 1)
        init_params = n_states - 1
        
        # Emission parameters
        if model.covariance_type == "full":
            # Means: n_states x n_features
            # Covariance: n_states x n_features x n_features
            means_params = n_states * n_features
            cov_params = n_states * n_features * (n_features + 1) // 2
        elif model.covariance_type == "diag":
            # Means: n_states x n_features
            # Covariance: n_states x n_features (diagonal)
            means_params = n_states * n_features
            cov_params = n_states * n_features
        elif model.covariance_type == "tied":
            # Means: n_states x n_features
            # Covariance: n_features x n_features (shared)
            means_params = n_states * n_features
            cov_params = n_features * (n_features + 1) // 2
        elif model.covariance_type == "spherical":
            # Means: n_states x n_features
            # Covariance: n_states (scalar variance)
            means_params = n_states * n_features
            cov_params = n_states
        else:
            raise ValueError(f"Unknown covariance type: {model.covariance_type}")
        
        return trans_params + init_params + means_params + cov_params
    
    def run_model_selection(self):
        """Run model selection on training data."""
        print("\n" + "=" * 80)
        print("MODEL SELECTION")
        print("=" * 80)
        
        all_configs = []
        restart_base = 42
        for n_states in self.cfg.state_range:
            for cov_type in self.cfg.covariance_types:
                for restart in range(self.cfg.n_restarts):
                    all_configs.append((n_states, cov_type, restart_base + restart))
        
        print(f"Total configurations to evaluate: {len(all_configs)}")
        
        # Run in parallel
        results = Parallel(n_jobs=-1, verbose=1)(
            delayed(self.fit_hmm)(
                n_states, cov_type, seed, self.X_train, self.train_lengths,
                self.cfg.n_iter, self.cfg.tol
            )
            for n_states, cov_type, seed in all_configs
        )
        
        # Collect valid results
        valid_results = []
        for (n_states, cov_type, seed), (model, bic) in zip(all_configs, results):
            if model is not None and bic is not None:
                valid_results.append({
                    "n_states": n_states,
                    "cov_type": cov_type,
                    "seed": seed,
                    "model": model,
                    "bic": bic,
                })
        
        print(f"Valid fits: {len(valid_results)}/{len(all_configs)}")
        
        # Select best model by BIC
        best = min(valid_results, key=lambda x: x["bic"])
        self.selected_model = best["model"]
        self.selected_config = {
            "n_states": best["n_states"],
            "cov_type": best["cov_type"],
            "bic": best["bic"],
        }
        
        print(f"\nSelected model: {best['n_states']} states, {best['cov_type']} covariance, BIC={best['bic']:.2f}")
        
        # Refit on train + validation
        print("\nRefitting on train + validation...")
        X_combined = np.vstack([self.X_train, self.X_val])
        lengths_combined = self.train_lengths + self.val_lengths
        
        refit_model, _ = self.fit_hmm(
            best["n_states"], best["cov_type"], best["seed"],
            X_combined, lengths_combined,
            self.cfg.n_iter, self.cfg.tol
        )
        
        if refit_model is not None:
            self.selected_model = refit_model
            print("Refit successful")
        else:
            print("Refit failed, using original model")
    
    def run_trading_backtest(self):
        """Run trading backtest on test data."""
        print("\n" + "=" * 80)
        print("TRADING BACKTEST")
        print("=" * 80)
        
        for asset in self.assets:
            print(f"\nRunning backtest for {asset}...")
            
            test_df = self.test_data[asset].copy()
            
            # Get predicted states
            test_features = test_df[self.FEATURE_COLS].to_numpy(dtype=float)
            test_lengths = [len(test_df)]
            
            predicted_states = self.selected_model.predict(test_features, lengths=test_lengths)
            
            # Label states by mean return
            state_means = []
            for state in range(self.selected_model.n_components):
                mask = predicted_states == state
                if np.sum(mask) > 0:
                    state_mean = np.mean(test_df.loc[mask, "log_return"])
                else:
                    state_mean = 0
                state_means.append(state_mean)
            
            # Economic labels
            state_labels = []
            for state_mean in state_means:
                if state_mean > 0:
                    state_labels.append("bull")
                else:
                    state_labels.append("bear")
            
            # Trading strategy: LONG if bull, FLAT if bear
            positions = []
            for state in predicted_states:
                if state_labels[state] == "bull":
                    positions.append(1)  # LONG
                else:
                    positions.append(0)  # FLAT
            
            # Apply minimum holding period
            min_hold = self.cfg.min_holding_periods
            last_trade_idx = -min_hold - 1
            filtered_positions = []
            
            for i, pos in enumerate(positions):
                if i - last_trade_idx >= min_hold:
                    filtered_positions.append(pos)
                    if pos != positions[i-1] if i > 0 else True:
                        last_trade_idx = i
                else:
                    filtered_positions.append(filtered_positions[-1] if filtered_positions else 0)
            
            test_df["position"] = filtered_positions
            
            # Calculate returns
            test_df["asset_return"] = test_df["log_return"]
            test_df["strategy_return"] = test_df["position"].shift(1) * test_df["asset_return"]
            
            # Calculate costs
            total_cost_bps = self.cfg.transaction_fee_bps + self.cfg.slippage_bps
            test_df["position_change"] = test_df["position"].diff().abs()
            test_df["transaction_cost"] = test_df["position_change"] * (total_cost_bps / 10000)
            
            # Net strategy return
            test_df["strategy_net_return"] = test_df["strategy_return"] - test_df["transaction_cost"]
            
            # Cumulative returns
            test_df["asset_cumulative"] = np.exp(test_df["asset_return"].cumsum())
            test_df["strategy_cumulative"] = np.exp(test_df["strategy_net_return"].cumsum())
            
            # Calculate metrics
            strategy_return_pct = (test_df["strategy_cumulative"].iloc[-1] - 1) * 100
            buy_hold_return_pct = (test_df["asset_cumulative"].iloc[-1] - 1) * 100
            excess_return_pct = strategy_return_pct - buy_hold_return_pct
            
            # Trade count
            trade_count = test_df["position_change"].sum()
            
            # Exposure
            exposure = test_df["position"].mean() * 100
            
            # Total costs
            total_costs_pct = test_df["transaction_cost"].sum() * 100
            
            # Sharpe ratio (annualized)
            strategy_returns = test_df["strategy_net_return"].dropna()
            asset_returns = test_df["asset_return"].dropna()
            
            if len(strategy_returns) > 1:
                strategy_sharpe = np.sqrt(8760) * strategy_returns.mean() / strategy_returns.std()
                asset_sharpe = np.sqrt(8760) * asset_returns.mean() / asset_returns.std()
            else:
                strategy_sharpe = 0
                asset_sharpe = 0
            
            print(f"  Strategy return: {strategy_return_pct:.2f}%")
            print(f"  Buy & hold return: {buy_hold_return_pct:.2f}%")
            print(f"  Excess return: {excess_return_pct:.2f}%")
            print(f"  Strategy Sharpe: {strategy_sharpe:.2f}")
            print(f"  Buy & hold Sharpe: {asset_sharpe:.2f}")
            print(f"  Trades: {int(trade_count)}")
            print(f"  Exposure: {exposure:.2f}%")
            print(f"  Costs: {total_costs_pct:.2f}%")
            
            # Save trading summary
            trading_dir = self.output_dir / "trading"
            trading_dir.mkdir(parents=True, exist_ok=True)
            
            summary = pd.DataFrame([{
                "asset": asset,
                "strategy_return_pct": strategy_return_pct,
                "buy_hold_return_pct": buy_hold_return_pct,
                "excess_return_pct": excess_return_pct,
                "strategy_sharpe": strategy_sharpe,
                "buy_hold_sharpe": asset_sharpe,
                "trades": int(trade_count),
                "exposure_pct": exposure,
                "costs_pct": total_costs_pct,
            }])
            
            summary_file = trading_dir / "trading_performance_summary.csv"
            summary.to_csv(summary_file, index=False)
            print(f"  Saved to: {summary_file}")
            
            # Generate trading performance graph
            self.generate_trading_graph(test_df, asset)
    
    def generate_trading_graph(self, test_df, asset):
        """Generate trading performance vs buy & hold graph."""
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        ax.plot(test_df.index, test_df["strategy_cumulative"], 
                label="HMM Strategy", color="#ff7f0e", linewidth=2)
        ax.plot(test_df.index, test_df["asset_cumulative"], 
                label="Buy & Hold", color="#1f77b4", linewidth=2, linestyle="--")
        
        ax.set_xlabel("Date", fontsize=12, fontweight="bold")
        ax.set_ylabel("Cumulative Return", fontsize=12, fontweight="bold")
        ax.set_title(f"{asset} Hourly Trading Performance vs Buy & Hold", 
                    fontsize=14, fontweight="bold")
        ax.legend(fontsize=11, loc="best")
        ax.grid(alpha=0.3)
        
        # Format y-axis as percentage
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{(y-1)*100:.0f}%"))
        
        plt.tight_layout()
        
        graph_file = self.output_dir / "thesis_reporting" / f"{asset.lower()}_trading_vs_buy_hold.png"
        graph_file.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(graph_file, dpi=300, bbox_inches='tight')
        print(f"  Graph saved to: {graph_file}")
        plt.close()
    
    def run(self):
        """Run the complete experiment."""
        print("\n" + "=" * 80)
        print("BTC-USD ONLY HOURLY HMM EXPERIMENT")
        print("=" * 80)
        print(f"Minimum holding period: {self.cfg.min_holding_periods} hours")
        
        self.load_data()
        
        if self.test_lengths:
            print(f"Expected trades: ~{int(self.test_lengths[0] / self.cfg.min_holding_periods)} trades")
        
        self.run_model_selection()
        self.run_trading_backtest()
        
        print("\n" + "=" * 80)
        print("EXPERIMENT COMPLETE")
        print("=" * 80)
        print(f"Results saved to: {self.output_dir}")


if __name__ == "__main__":
    config = HourlyBTCOnlyConfig()
    experiment = HourlyBTCOnlyExperiment(config)
    experiment.run()
