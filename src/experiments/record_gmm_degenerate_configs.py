"""Record statistics for GMM configurations whose restarts were all rejected
as degenerate during model selection.

The main selection loop discards degenerate fits (min component weight <
min_component_weight) before recording them, so their likelihood/BIC values
never reach the results CSVs. This script re-fits those configurations with
the identical GaussianMixture settings and seeds, records the statistics
*including* degenerate fits, and writes:

    reports/gmm_experiment_hourly/results/
        gmm_degenerate_config_restarts.csv

Usage:
    python3 src/experiments/record_gmm_degenerate_configs.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gmm_experiment_hourly import (
    GMMExperimentConfig,
    GMMThesisExperiment,
)

# Configurations with zero non-degenerate restarts in the official run.
DEGENERATE_CONFIGS = [
    (5, "full"),
    (5, "spherical"),
    (6, "diag"),
    (6, "spherical"),
]


def main() -> None:
    cfg = GMMExperimentConfig()
    exp = GMMThesisExperiment(cfg)

    asset_data = exp.load_data()
    train_data, _, _ = exp.split_data(asset_data)
    feature_means, feature_stds = exp.fit_standardizer(train_data)
    train_scaled = {
        asset: exp.standardize_sequence(df, feature_means, feature_stds)
        for asset, df in train_data.items()
    }
    X_train = np.vstack([train_scaled[a] for a in exp.assets])
    n_obs = len(X_train)
    print(f"Pooled training observations: {n_obs}")

    rows = []
    for n_components, cov_type in DEGENERATE_CONFIGS:
        for restart in range(cfg.n_restarts):
            seed = cfg.random_seed + restart
            model = GaussianMixture(
                n_components=n_components,
                covariance_type=cov_type,
                max_iter=cfg.max_iter,
                random_state=seed,
                init_params="k-means++",
            )
            model.fit(X_train)

            ll_mean = model.score(X_train)
            ll_total = ll_mean * n_obs
            n_params = exp.estimate_n_params(model)
            min_weight = float(np.min(model.weights_))
            rows.append(
                {
                    "n_components": n_components,
                    "covariance_type": cov_type,
                    "restart": restart,
                    "random_state": seed,
                    "train_mean_log_likelihood": ll_mean,
                    "train_log_likelihood": ll_total,
                    "n_parameters": n_params,
                    "min_component_weight": min_weight,
                    "degenerate": bool(min_weight < cfg.min_component_weight),
                    "AIC": exp.calculate_aic(ll_total, n_params),
                    "BIC": exp.calculate_bic(ll_total, n_params, n_obs),
                    "converged": bool(model.converged_),
                    "iterations": int(model.n_iter_),
                }
            )
            print(
                f"  {n_components}/{cov_type} seed={seed}: "
                f"LL={ll_total:.2f} BIC={rows[-1]['BIC']:.2f} "
                f"min_w={min_weight:.6f} conv={model.converged_}"
            )

    out = pd.DataFrame(rows)
    out_path = (
        Path("reports/gmm_experiment_hourly/results")
        / "gmm_degenerate_config_restarts.csv"
    )
    out.to_csv(out_path, index=False)
    print(f"\nSaved {len(out)} rows to {out_path}")

    # Best (lowest-BIC) restart per degenerate config for the thesis table.
    print("\nBest restart per configuration:")
    for (k, c), grp in out.groupby(["n_components", "covariance_type"]):
        best = grp.loc[grp["BIC"].idxmin()]
        print(
            f"  {k} {c}: BIC={best['BIC']:.2f} LL={best['train_log_likelihood']:.2f} "
            f"k={int(best['n_parameters'])} min_w={best['min_component_weight']:.6f}"
        )


if __name__ == "__main__":
    main()
