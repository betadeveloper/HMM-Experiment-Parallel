# Task-Level Parallel Optimization of Hidden Markov Models for Cryptocurrency Regime Detection, Forecasting, and Trading Strategy Evaluation

This project implements a parallelized framework for Hidden Markov Models (HMM) to analyze and predict cryptocurrency price regimes, with an integrated trading strategy based on optimized HMM signals.

## Prerequisites

Ensure you have Python installed. The project dependencies are listed in `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Clean Pipeline

To generate the complete results for the thesis, follow this sequence of commands from the project root directory:

### Step 1: Hyperparameter Optimization (Benchmarking)
Run the parallel optimization to benchmark scaling performance and find the best HMM configuration based on RMSE, AIC, and BIC. This script utilizes multi-core processing to perform parallel grid searches.

```bash
python3 src/experiments/run_hyperparameter_optimization.py
```

**Output:**
- Best parameters saved to `data/processed/best_hmm_params.json`
- Scaling performance plots in `plots/scaling_performance.png`
- Execution time analysis in `plots/execution_time_by_workers.png`

**Note**: This script is for benchmarking parallel scaling performance. The actual trading strategy uses asset-specific optimization from Step 2.

### Step 2: Multi-Asset Experiment (BTC, ETH, LTC)
Train the HMM using asset-specific optimized parameters for each cryptocurrency, compute forecast metrics (Diebold-Mariano, Z-test), and generate comprehensive visualizations. This step performs the actual HMM optimization used for trading.

```bash
python3 src/experiments/run_multi_asset_experiment.py
```

**Output:**
- Raw data: `data/raw/{asset}_daily.csv`
- Processed data with states: `data/processed/{asset}_features_states.csv`
- Regime statistics: `data/processed/{asset}_regime_statistics.csv`
- Asset-specific optimized parameters: `data/processed/{asset}_best_params.json`
- Plots in `plots/`:
  - `{asset}_regimes_price.png`
  - `{asset}_state_probabilities.png`
  - `{asset}_transition_matrix.png`
  - `{asset}_convergence.png`
  - `{asset}_regime_returns_distribution.png`
  - `{asset}_forecast.png`
  - `{asset}_residuals.png`
- Performance metrics: `reports/model_diagnostics/all_assets_model_performance.csv`
- Diebold-Mariano results: `reports/model_diagnostics/diebold_mariano_results.csv`

### Step 3: Trading Strategy Analysis
Run the optimized trading strategy that uses the HMM regime signals from Step 2 to generate trading decisions. This script verifies that signals are generated from the optimized HMM model and provides comprehensive backtesting results.

```bash
python3 src/experiments/run_optimized_strategy.py
```

**Output:**
- Strategy performance plots: `reports/optimized_strategy/{asset}_optimized_strategy.png`
- Monthly return analysis: `reports/optimized_strategy/{asset}_monthly_returns.png`
- Trade visualization: `reports/optimized_strategy/{asset}_trades_analysis.png`
- Performance metrics table: `reports/optimized_strategy/performance_metrics_table.png`
- Comprehensive metrics: `reports/optimized_strategy/all_assets_performance_metrics.csv`

## Output Locations

- **Raw Data**: `data/raw/`
- **Processed Data**: `data/processed/`
- **Plots**: `plots/`
- **Reports**: `reports/model_diagnostics/`, `reports/optimized_strategy/`

## Key Features

- **Parallel HMM Optimization**: Multi-core hyperparameter search with performance benchmarking
- **Multi-Asset Support**: BTC, ETH, LTC cryptocurrency analysis
- **Regime Detection**: Automatic identification of bull, bear, and neutral market regimes
- **Trading Strategy**: Signal generation from optimized HMM regimes with comprehensive backtesting
- **Performance Metrics**: RMSE, AIC, BIC, Diebold-Mariano test, Sharpe ratio, maximum drawdown
- **Scientific Visualization**: Publication-quality plots for thesis documentation

## Signal Generation Process

See `SIGNAL_GENERATION_PROCESS.md` for detailed documentation of how trading signals are generated from the optimized HMM model parameters.

## Thesis Alignment

This project aligns with the thesis title: **"Task-Level Parallel Optimization of Hidden Markov Models for Cryptocurrency Regime Detection, Forecasting, and Trading Strategy Evaluation"**

- **Task-Level Parallel Optimization**: Implemented in Step 1 (benchmarking) and Step 2 (asset-specific optimization)
- **Cryptocurrency Regime Detection**: HMM identifies bull/bear/neutral regimes in Step 2
- **Forecasting**: One-step-ahead forecasting with Diebold-Mariano tests in Step 2
- **Trading Strategy Evaluation**: Comprehensive backtesting with out-of-sample validation in Step 3
