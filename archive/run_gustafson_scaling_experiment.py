"""
Gustafson's Law Scaled-Workload Experiment for HMM Optimization

This experiment evaluates how the HMM optimization framework performs when the number
of independent HMM fitting tasks increases proportionally with the number of available workers.

Design:
- Worker configurations: 1, 2, 4, 8 workers
- Corresponding workloads: 10, 20, 40, 80 independent fitting tasks
- Each worker receives approximately 10 tasks
- Measures both sequential and parallel execution times for identical workloads
- Calculates scaled speedup, parallel efficiency, and estimated serial fraction
"""

import sys
from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from datetime import datetime
import platform
import os

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import fetch_coinbase_candles

# Suppress numerical warnings
import warnings
warnings.filterwarnings("ignore", message=".*overflow encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*divide by zero encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*invalid value encountered in matmul.*")
warnings.filterwarnings("ignore", message=".*Some rows of transmat_.*")


class GustafsonScalingExperiment:
    """Gustafson's Law scaled-workload experiment for HMM optimization."""
    
    def __init__(self):
        # Experiment configuration - matches hourly experiment
        self.assets = ("BTC-USD", "ETH-USD", "LTC-USD")
        self.state_range = (2, 3, 4, 5, 6)
        self.covariance_types = ("full", "diag", "tied", "spherical")
        self.n_iter = 300
        self.tol = 1e-4
        self.start_date = "2024-01-01T00:00:00Z"
        self.end_date = "2026-01-01T00:00:00Z"
        self.granularity = 3600  # Hourly
        self.rolling_vol_window = 24
        self.train_fraction = 0.60
        
        # Feature columns
        self.FEATURE_COLS = ["log_return", "range_pct", "vol_change", "rolling_vol"]
        
        # Workload configurations
        self.workload_configs = [
            {"workers": 1, "total_tasks": 10, "tasks_per_worker": 10},
            {"workers": 2, "total_tasks": 20, "tasks_per_worker": 10},
            {"workers": 4, "total_tasks": 40, "tasks_per_worker": 10},
            {"workers": 8, "total_tasks": 80, "tasks_per_worker": 10},
        ]
        
        # Repetitions for statistical significance
        self.n_repetitions = 5
        self.n_warmup_runs = 2
        
        # Output directory
        self.output_dir = Path("reports/gustafson_scaling_experiment")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # System info
        self.system_info = self._collect_system_info()
        
        # Training data
        self.X_train = None
        self.train_lengths = None
        
    def _collect_system_info(self):
        """Collect system information for reproducibility."""
        return {
            "cpu_model": platform.processor(),
            "physical_cores": os.cpu_count(),
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "python_version": platform.python_version(),
            "hostname": platform.node(),
            "timestamp": datetime.utcnow().isoformat(),
        }
    
    def load_training_data(self):
        """Load and prepare training data from hourly experiment."""
        print("\n" + "=" * 80)
        print("LOADING TRAINING DATA")
        print("=" * 80)
        
        train_data = {}
        for asset in self.assets:
            print(f"Loading {asset}...")
            df = fetch_coinbase_candles(
                product_id=asset,
                start_iso=self.start_date,
                end_iso=self.end_date,
                granularity=self.granularity,
                max_points=300,
                pause=0.2,
            )
            
            df = df.copy()
            df.index = pd.to_datetime(df.index, utc=True)
            df = df.sort_index()
            df["log_return"] = np.log(df["close"] / df["close"].shift(1))
            df["range_pct"] = (df["high"] - df["low"]) / df["close"]
            df["vol_change"] = df["volume"].pct_change()
            df["rolling_vol"] = df["log_return"].rolling(window=self.rolling_vol_window).std()
            df = df.dropna(subset=self.FEATURE_COLS).copy()
            
            n = len(df)
            train_end = int(n * self.train_fraction)
            train_data[asset] = df.iloc[:train_end].copy()
            print(f"  {asset}: {len(train_data[asset])} training observations")
        
        self.X_train = np.vstack([
            train_data[a][self.FEATURE_COLS].to_numpy(dtype=float)
            for a in self.assets
        ])
        self.train_lengths = [len(train_data[a]) for a in self.assets]
        
        print(f"\nTotal training observations: {self.X_train.shape[0]}")
        print(f"Data shape: {self.X_train.shape}")
    
    def generate_task_list(self, n_tasks):
        """Generate a balanced list of HMM fitting tasks with uniform complexity distribution."""
        print(f"\nGenerating {n_tasks} fitting tasks...")
        
        # Base configurations (model configurations from hourly experiment)
        base_configs = []
        for n_states in self.state_range:
            for cov_type in self.covariance_types:
                base_configs.append((n_states, cov_type))
        
        print(f"  Base configurations: {len(base_configs)}")
        print(f"  States: {self.state_range}")
        print(f"  Covariance types: {self.covariance_types}")
        
        # Generate balanced tasks: ensure each configuration appears roughly equally
        # For 10 tasks: cycle through all 20 configs, take first 10
        # For 20 tasks: cycle through all 20 configs twice
        # For 40 tasks: cycle through all 20 configs twice, with additional restarts
        # For 80 tasks: cycle through all 20 configs 4 times
        
        tasks = []
        seed_base = 42
        
        # Calculate how many times to cycle through base configs
        cycles_needed = (n_tasks + len(base_configs) - 1) // len(base_configs)
        
        for cycle in range(cycles_needed):
            for config_idx, (n_states, cov_type) in enumerate(base_configs):
                if len(tasks) >= n_tasks:
                    break
                seed = seed_base + cycle * len(base_configs) + config_idx
                tasks.append((n_states, cov_type, seed))
        
        print(f"  Generated {len(tasks)} tasks")
        print(f"  Cycles through base configs: {cycles_needed}")
        print(f"  Tasks per configuration: {n_tasks / len(base_configs):.2f}")
        
        # Verify balance: count tasks by state count
        state_counts = {}
        for n_states, _, _ in tasks:
            state_counts[n_states] = state_counts.get(n_states, 0) + 1
        print(f"  Tasks by state count: {state_counts}")
        
        return tasks
    
    def fit_hmm_task(self, n_states, cov_type, seed, X, lengths, n_iter, tol):
        """Single HMM fitting task - identical to existing implementation."""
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
                return 0
            if not np.all(np.isfinite(model.transmat_)):
                return 0
            if not np.isfinite(model.score(X, lengths=lengths)):
                return 0
            
            return 1
        except Exception as e:
            print(f"    ⚠️ Task failed: n_states={n_states}, cov_type={cov_type}, seed={seed}, error={e}")
            return 0
    
    def run_workload(self, tasks, n_workers, mode="parallel"):
        """Run a workload either sequentially or in parallel with identical execution paths."""
        print(f"\n  Running {mode} execution with {n_workers} worker(s)...")
        print(f"  Total tasks: {len(tasks)}")
        
        # Import HMM module once to avoid import timing differences
        from hmmlearn.hmm import GaussianHMM
        
        start_time = time.time()
        successful_fits = 0
        total_fits = len(tasks)
        
        if mode == "sequential" or n_workers == 1:
            # Sequential execution - explicit loop
            for n_states, cov_type, seed in tasks:
                result = self.fit_hmm_task(
                    n_states, cov_type, seed, self.X_train, self.train_lengths,
                    self.n_iter, self.tol
                )
                successful_fits += result
        else:
            # Parallel execution
            try:
                with Parallel(n_jobs=n_workers, verbose=0, pre_dispatch='2*n_jobs') as parallel:
                    results = parallel(
                        delayed(self.fit_hmm_task)(
                            n_states, cov_type, seed, self.X_train, self.train_lengths,
                            self.n_iter, self.tol
                        )
                        for n_states, cov_type, seed in tasks
                    )
                    successful_fits = sum(results)
            except Exception as e:
                print(f"    ⚠️ Parallel execution failed: {e}")
                # Fallback to sequential
                for n_states, cov_type, seed in tasks:
                    result = self.fit_hmm_task(
                        n_states, cov_type, seed, self.X_train, self.train_lengths,
                        self.n_iter, self.tol
                    )
                    successful_fits += result
        
        elapsed_time = time.time() - start_time
        throughput = successful_fits / elapsed_time if elapsed_time > 0 else 0
        
        print(f"  Execution time: {elapsed_time:.2f}s")
        print(f"  Successful fits: {successful_fits}/{total_fits}")
        print(f"  Throughput: {throughput:.4f} fits/s")
        
        return {
            "elapsed_time": elapsed_time,
            "successful_fits": successful_fits,
            "total_fits": total_fits,
            "throughput": throughput,
        }
    
    def run_workload_comparison(self, total_tasks, n_workers):
        """Run both sequential and parallel execution for the same workload with repetitions."""
        print("\n" + "=" * 80)
        print(f"WORKLOAD: {total_tasks} tasks, {n_workers} worker(s)")
        print("=" * 80)
        
        # Generate task list once (same for all repetitions)
        tasks = self.generate_task_list(total_tasks)
        
        # Warm-up runs (to stabilize system state)
        print(f"\nRunning {self.n_warmup_runs} warm-up run(s)...")
        for i in range(self.n_warmup_runs):
            print(f"  Warm-up run {i+1}/{self.n_warmup_runs}...")
            self.run_workload(tasks, 1, mode="sequential")
        
        # Sequential repetitions
        print(f"\n--- Sequential Execution ({self.n_repetitions} repetitions) ---")
        sequential_times = []
        sequential_successful = []
        
        for rep in range(self.n_repetitions):
            print(f"  Repetition {rep+1}/{self.n_repetitions}...")
            result = self.run_workload(tasks, 1, mode="sequential")
            sequential_times.append(result["elapsed_time"])
            sequential_successful.append(result["successful_fits"])
        
        # Parallel repetitions
        print(f"\n--- Parallel Execution ({self.n_repetitions} repetitions) ---")
        parallel_times = []
        parallel_successful = []
        
        for rep in range(self.n_repetitions):
            print(f"  Repetition {rep+1}/{self.n_repetitions}...")
            result = self.run_workload(tasks, n_workers, mode="parallel")
            parallel_times.append(result["elapsed_time"])
            parallel_successful.append(result["successful_fits"])
        
        # Calculate statistics
        median_sequential_time = np.median(sequential_times)
        median_parallel_time = np.median(parallel_times)
        std_sequential_time = np.std(sequential_times)
        std_parallel_time = np.std(parallel_times)
        
        median_sequential_throughput = (sequential_successful[0] / median_sequential_time) if median_sequential_time > 0 else 0
        median_parallel_throughput = (parallel_successful[0] / median_parallel_time) if median_parallel_time > 0 else 0
        
        # Calculate metrics using median times
        scaled_speedup = median_sequential_time / median_parallel_time if median_parallel_time > 0 else 0
        parallel_efficiency = (scaled_speedup / n_workers) * 100 if n_workers > 0 else 0
        
        # Estimate serial fraction (Gustafson's Law) - only for p > 1
        if n_workers > 1:
            serial_fraction = (n_workers - scaled_speedup) / (n_workers - 1) if n_workers > 1 else 0
        else:
            serial_fraction = np.nan  # Not defined for p=1
        
        print(f"\n  Sequential times: {sequential_times}")
        print(f"  Sequential median: {median_sequential_time:.2f}s (±{std_sequential_time:.2f}s)")
        print(f"  Parallel times: {parallel_times}")
        print(f"  Parallel median: {median_parallel_time:.2f}s (±{std_parallel_time:.2f}s)")
        print(f"  Scaled speedup: {scaled_speedup:.2f}x")
        print(f"  Parallel efficiency: {parallel_efficiency:.1f}%")
        if n_workers > 1:
            print(f"  Serial fraction: {serial_fraction:.3f}")
        
        return {
            "workers": n_workers,
            "total_tasks": total_tasks,
            "tasks_per_worker": total_tasks / n_workers,
            "sequential_times": sequential_times,
            "parallel_times": parallel_times,
            "sequential_median": median_sequential_time,
            "parallel_median": median_parallel_time,
            "sequential_std": std_sequential_time,
            "parallel_std": std_parallel_time,
            "sequential_throughput": median_sequential_throughput,
            "parallel_throughput": median_parallel_throughput,
            "sequential_successful": np.median(sequential_successful),
            "parallel_successful": np.median(parallel_successful),
            "scaled_speedup": scaled_speedup,
            "parallel_efficiency": parallel_efficiency,
            "serial_fraction": serial_fraction,
        }
    
    def run_experiment(self):
        """Run the complete Gustafson's Law scaling experiment."""
        print("\n" + "=" * 80)
        print("GUSTAFSON'S LAW SCALED-WORKLOAD EXPERIMENT")
        print("=" * 80)
        print("Evaluating HMM optimization with proportionally scaled workloads")
        print()
        
        # Load training data
        self.load_training_data()
        
        # Run workload comparisons
        results = []
        
        for config in self.workload_configs:
            result = self.run_workload_comparison(
                config["total_tasks"],
                config["workers"]
            )
            results.append(result)
        
        # Create results DataFrame with all measurements
        detailed_results = []
        for result in results:
            detailed_results.append({
                "workers": result["workers"],
                "total_tasks": result["total_tasks"],
                "tasks_per_worker": result["tasks_per_worker"],
                "sequential_median": result["sequential_median"],
                "parallel_median": result["parallel_median"],
                "sequential_std": result["sequential_std"],
                "parallel_std": result["parallel_std"],
                "sequential_throughput": result["sequential_throughput"],
                "parallel_throughput": result["parallel_throughput"],
                "sequential_successful": result["sequential_successful"],
                "parallel_successful": result["parallel_successful"],
                "scaled_speedup": result["scaled_speedup"],
                "parallel_efficiency": result["parallel_efficiency"],
                "serial_fraction": result["serial_fraction"],
            })
        
        df = pd.DataFrame(detailed_results)
        
        # Save detailed results with all repetitions
        results_file = self.output_dir / "gustafson_scaling_results.csv"
        df.to_csv(results_file, index=False)
        print(f"\n✅ Results saved to: {results_file}")
        
        # Save raw repetition data separately
        raw_results = []
        for result in results:
            for i in range(len(result["sequential_times"])):
                raw_results.append({
                    "workers": result["workers"],
                    "total_tasks": result["total_tasks"],
                    "repetition": i + 1,
                    "sequential_time": result["sequential_times"][i],
                    "parallel_time": result["parallel_times"][i],
                    "sequential_successful": result["sequential_successful"],
                    "parallel_successful": result["parallel_successful"],
                })
        
        raw_df = pd.DataFrame(raw_results)
        raw_file = self.output_dir / "gustafson_scaling_raw_measurements.csv"
        raw_df.to_csv(raw_file, index=False)
        print(f"✅ Raw measurements saved to: {raw_file}")
        
        # Save system info
        system_file = self.output_dir / "system_info.json"
        with open(system_file, 'w') as f:
            json.dump(self.system_info, f, indent=2)
        print(f"✅ System info saved to: {system_file}")
        
        # Print summary table
        print("\n" + "=" * 80)
        print("RESULTS SUMMARY")
        print("=" * 80)
        print(df.to_string(index=False))
        
        # Generate charts
        self.generate_charts(df)
        
        return df
    
    def generate_charts(self, df):
        """Generate thesis-ready charts for the experiment results."""
        import matplotlib.pyplot as plt
        
        # Create figure with four subplots as requested
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Figure 1: Execution Time vs Worker Count
        ax1.errorbar(df["workers"], df["sequential_median"], yerr=df["sequential_std"], 
                    fmt='o-', linewidth=2, markersize=8, color='#1f77b4', label='Sequential Execution', capsize=5)
        ax1.errorbar(df["workers"], df["parallel_median"], yerr=df["parallel_std"],
                    fmt='s--', linewidth=2, markersize=8, color='#ff7f0e', label='Parallel Execution', capsize=5)
        ax1.set_xlabel('Number of Workers', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
        ax1.set_title('Figure 1: Execution Time vs Worker Count', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11, loc='upper left')
        ax1.grid(alpha=0.3)
        ax1.set_xticks(df["workers"])
        
        # Figure 2: Parallel Throughput vs Worker Count
        ax2.plot(df["workers"], df["parallel_throughput"], 'o-', linewidth=2, markersize=8, color='#2ca02c')
        ax2.set_xlabel('Number of Workers', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Parallel Throughput (fits/second)', fontsize=12, fontweight='bold')
        ax2.set_title('Figure 2: Parallel Throughput vs Worker Count', fontsize=14, fontweight='bold')
        ax2.grid(alpha=0.3)
        ax2.set_xticks(df["workers"])
        
        # Add throughput values as annotations
        for idx, row in df.iterrows():
            ax2.annotate(f'{row["parallel_throughput"]:.2f} fits/s',
                       xy=(row["workers"], row["parallel_throughput"]),
                       xytext=(0, 10), textcoords='offset points',
                       fontsize=10, ha='center')
        
        # Figure 3: Scaled Workload: Tasks vs Worker Count
        ax3.plot(df["workers"], df["total_tasks"], 'o-', linewidth=2, markersize=8, color='#ff7f0e')
        ax3.set_xlabel('Number of Workers', fontsize=12, fontweight='bold')
        ax3.set_ylabel('Total Fitting Tasks', fontsize=12, fontweight='bold')
        ax3.set_title('Figure 3: Scaled Workload: Tasks vs Worker Count', fontsize=14, fontweight='bold')
        ax3.grid(alpha=0.3)
        ax3.set_xticks(df["workers"])
        
        # Add efficiency annotations (only for valid cases, p > 1)
        for idx, row in df.iterrows():
            if row["workers"] > 1:
                ax3.annotate(f'{row["parallel_efficiency"]:.1f}% efficiency',
                           xy=(row["workers"], row["total_tasks"]),
                           xytext=(0, 10), textcoords='offset points',
                           fontsize=10, ha='center',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.3))
        
        # Figure 4: Scaled Speedup vs Worker Count (only for p > 1)
        df_speedup = df[df["workers"] > 1].copy()
        ax4.plot(df_speedup["workers"], df_speedup["scaled_speedup"], 'o-', linewidth=2, markersize=8, color='#9467bd')
        ax4.set_xlabel('Number of Workers', fontsize=12, fontweight='bold')
        ax4.set_ylabel('Measured Scaled Speedup', fontsize=12, fontweight='bold')
        ax4.set_title('Figure 4: Scaled Speedup vs Worker Count', fontsize=14, fontweight='bold')
        ax4.grid(alpha=0.3)
        ax4.set_xticks(df_speedup["workers"])
        
        # Add speedup values as annotations
        for idx, row in df_speedup.iterrows():
            ax4.annotate(f'{row["scaled_speedup"]:.2f}x',
                       xy=(row["workers"], row["scaled_speedup"]),
                       xytext=(0, 10), textcoords='offset points',
                       fontsize=10, ha='center')
        
        plt.tight_layout()
        
        # Save as PNG
        chart_file = self.output_dir / "gustafson_scaling_charts.png"
        plt.savefig(chart_file, dpi=300, bbox_inches='tight')
        print(f"✅ Charts saved to: {chart_file}")
        
        # Save as PDF
        pdf_file = self.output_dir / "gustafson_scaling_charts.pdf"
        plt.savefig(pdf_file, format='pdf', bbox_inches='tight')
        print(f"✅ Charts saved to: {pdf_file}")
        
        plt.close()


if __name__ == "__main__":
    experiment = GustafsonScalingExperiment()
    results = experiment.run_experiment()
    
    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETE")
    print("=" * 80)
    print(f"Results saved to: {experiment.output_dir}")
    print("\nKey Findings:")
    print(f"  - Parallel execution time stability: Check if time remains ~constant")
    print(f"  - Scaled speedup: Ideally ~1.0x (linear workload scaling)")
    print(f"  - Parallel efficiency: Higher is better, >50% is good")
    print(f"  - Serial fraction: Lower is better, indicates less overhead")
