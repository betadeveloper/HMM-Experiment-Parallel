# Parallel Hidden Markov Models for Cryptocurrency Price and Regime Prediction

This project implements a parallelized framework for Hidden Markov Models (HMM) to analyze and predict cryptocurrency price regimes, specifically for Bitcoin (BTC).

## Prerequisites

Ensure you have Python installed. The project dependencies are listed in `requirements.txt`.

```bash
pip install -r requirements.txt
```

## Running the Experiments

To generate the results for the thesis experiment, follow this sequence of commands from the project root directory:

1. **Hyperparameter Optimization**
   Run the parallel optimization to find the best HMM configuration (e.g., number of states, covariance type) based on RMSE, AIC, and BIC. This script utilizes multi-core processing to perform parallel grid searches, resulting in significant speedup compared to sequential execution.
   ```bash
   python3 src/experiments/run_hyperparameter_optimization.py
   ```

2. **Main Multi-Asset Experiment** (BTC, ETH, LTC)
   Train the HMM using the optimal parameters, compute forecast metrics (Diebold-Mariano, Z-test), and generate visualizations for all supported assets.
   ```bash
   python3 src/experiments/run_multi_asset_experiment.py
   ```

## Output Locations
    
    - **Plots**: Saved in `plots/` (`{asset}_regimes_price.png`, `{asset}_state_probabilities.png`, etc.).
    - **Tables**: Regime statistics saved in `data/processed/{asset}_regime_statistics.csv`.
- **Metrics**: Printed to the terminal during `run_multi_asset_experiment.py`.
- **Processed Data**: `data/processed/{asset}_features_states.csv`.
