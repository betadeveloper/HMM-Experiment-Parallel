from __future__ import annotations
"""
Comparative regime-visualisation analysis: Fixed 4-state HMM and
4-component GMM vs. the Optimized 6-state HMM.

Produces, for each benchmark model, the same two figures as the optimized
HMM analysis (regime timeline + posterior-confidence), using identical
test-period timestamps, asset ordering and price series:

  - Fixed HMM: argmax of causal filtered probabilities P(S_t|O_1:t),
    recomputed by refitting the identical final model (4-state/diag,
    seed 20260910, train+validation) and forward-filtering each test
    sequence warm-started from the preceding segment. No Viterbi.
  - GMM: argmax of current-observation posterior responsibilities
    tau_{t,k} = p(z_t=k | x_t). These are NON-TEMPORAL mixture-component
    classifications, not Markov states; no transition structure exists.

Nothing is refit differently, no seed/hyperparameter is changed, and no
test observation influences any fitted quantity.

Outputs:
  reports/hmm_experiment_hourly_baseline/regime_analysis/*.csv
  reports/gmm_experiment_hourly/regime_analysis/*.csv
  reports/hmm_experiment_hourly_baseline/thesis_reporting/hmm_fixed_*.png
  reports/gmm_experiment_hourly/thesis_reporting/gmm_*.png
  reports/regime_model_comparison.csv
  reports/regime_confidence_comparison.csv
  reports/regime_model_comparison.md
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec
from sklearn.mixture import GaussianMixture

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments.analyze_hmm_regimes import runs_of  # noqa: E402

ASSETS = ["BTC-USD", "ETH-USD", "LTC-USD"]
N_FIG = 12
STATE_COLORS_4 = ["#2166ac", "#d6604d", "#4dac26", "#b8e186"]
STATE_COLORS_6 = ["#2166ac", "#67a9cf", "#d6604d", "#f4a582",
                  "#4dac26", "#b8e186"]

BASE = PROJECT_ROOT / "reports"
OPT_DIR = BASE / "hmm_experiment_hourly"
FIX_DIR = BASE / "hmm_experiment_hourly_baseline"
GMM_DIR = BASE / "gmm_experiment_hourly"


# ---------------------------------------------------------------------------
# Shared figure helpers (same layout as the optimized-HMM figures)
# ---------------------------------------------------------------------------

def _common_price_series() -> dict:
    """Dates + log-price index identical to the optimized-HMM Figure A."""
    out = {}
    for asset in ASSETS:
        df = pd.read_csv(OPT_DIR / "forecasts" / f"{asset}_test_forecasts.csv")
        df["date"] = pd.to_datetime(df["date"], utc=True)
        df = df.sort_values("date").reset_index(drop=True)
        lpi = df["actual_return"].cumsum()
        lpi = lpi - lpi.iloc[0]
        out[asset] = {"date": df["date"].to_numpy(), "log_price_index": lpi.to_numpy()}
    return out


def prob_stats(probs: np.ndarray) -> dict:
    """max prob, margin, entropy for a (T,K) probability matrix."""
    mx = probs.max(axis=1)
    srt = np.sort(probs, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.where(probs > 0, np.log(probs), 0.0)
    entropy = -(probs * logp).sum(axis=1)
    return {"max_prob": mx, "margin": margin, "entropy": entropy}


def figure_timeline(common: dict, assignments: dict, n_states: int,
                    colors: list, suptitle: str,
                    out_path: Path, strip_label: str,
                    legend_y: float = 0.02) -> Path:
    fig = plt.figure(figsize=(N_FIG, 10))
    gs = GridSpec(6, 1, height_ratios=[2.0, 0.9, 2.0, 0.9, 2.0, 0.9],
                  hspace=0.10)
    cmap = ListedColormap(colors)
    cmap.set_bad("white")

    for idx, asset in enumerate(ASSETS):
        dates = common[asset]["date"]
        states = assignments[asset]
        ax_price = fig.add_subplot(gs[idx * 2])
        ax_state = fig.add_subplot(gs[idx * 2 + 1], sharex=ax_price)

        ax_price.plot(dates, common[asset]["log_price_index"],
                      color="black", lw=0.8)
        ax_price.set_ylabel(f"{asset}\nlog price index", fontsize=9)
        ax_price.tick_params(labelsize=8, labelbottom=False)
        ax_price.grid(alpha=0.3)

        ax_state.imshow(
            states.reshape(1, -1), aspect="auto", cmap=cmap,
            vmin=1, vmax=n_states,
            extent=[dates[0], dates[-1], 0.4, 1.6],
            interpolation="nearest",
        )
        ax_state.set_yticks([1.0])
        ax_state.set_yticklabels([strip_label])
        ax_state.set_ylim(0.4, 1.6)
        ax_state.margins(x=0.015)
        ax_state.tick_params(labelsize=8)
        ax_state.set_ylabel("regime", fontsize=8)

        for c in np.where(np.diff(states) != 0)[0]:
            ax_state.axvline(dates[c + 1], color="white", lw=0.4, alpha=0.8)

        if idx == len(ASSETS) - 1:
            ax_state.set_xlabel("Date (UTC)", fontsize=9)
        else:
            ax_state.tick_params(labelbottom=False)

    handles = [Patch(facecolor=colors[s - 1], edgecolor="black",
                     label=f"{strip_label} {s}")
               for s in range(1, n_states + 1)]
    fig.legend(handles=handles, loc="lower center", ncol=n_states,
               fontsize=9, frameon=False, bbox_to_anchor=(0.5, legend_y))
    fig.suptitle(suptitle, fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


def figure_confidence(common: dict, probs_stats: dict, assignments: dict,
                      n_states: int, colors: list, suptitle: str,
                      out_path: Path) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(N_FIG, 8), sharex=False)
    cmap = ListedColormap(colors)
    cmap.set_bad("white")

    for idx, asset in enumerate(ASSETS):
        dates = common[asset]["date"]
        st = probs_stats[asset]
        ax = axes[idx]

        ax.fill_between(dates, st["max_prob"], color="#d6604d", alpha=0.35,
                        label="max prob")
        ax.plot(dates, st["max_prob"], color="#d6604d", lw=0.6)
        for thr, ls in [(0.5, ":"), (0.7, "--")]:
            ax.axhline(thr, color="gray", lw=0.6, ls=ls)

        ax2 = ax.twinx()
        ax2.imshow(assignments[asset].reshape(1, -1), aspect="auto",
                   cmap=cmap, vmin=1, vmax=n_states,
                   extent=[dates[0], dates[-1], 0, 1],
                   interpolation="nearest")
        ax2.set_ylim(0, 1)
        ax2.set_yticks([])
        ax2.spines[["top", "right", "left"]].set_visible(False)

        ax.set_ylim(0, 1.05)
        ax.margins(x=0.015)
        ax.set_ylabel(f"{asset}\nmax prob", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.3, axis="y")
        if idx == len(ASSETS) - 1:
            ax.set_xlabel("Date (UTC)", fontsize=9)
        else:
            ax.tick_params(labelbottom=False)

    fig.suptitle(suptitle, fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    return out_path


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def assignment_stats(model_name: str, probs: dict, n_states: int) -> tuple:
    """probs: asset -> (T,K). Returns (persistence_df, confidence_df)."""
    pers_rows, conf_rows = [], []
    for asset in ASSETS:
        p = probs[asset]
        states = p.argmax(axis=1) + 1
        n = len(states)
        runs = runs_of(states)
        transitions = int(np.sum(states[1:] != states[:-1]))
        for k in range(1, n_states + 1):
            k_runs = [l for s, l in runs if s == k]
            pers_rows.append({
                "model": model_name, "asset": asset, "state": k,
                "test_occupancy_pct": round(float(np.mean(states == k)) * 100, 4),
                "n_observations": int(np.sum(states == k)),
                "n_runs": len(k_runs),
                "median_duration_h": float(np.median(k_runs)) if k_runs else np.nan,
                "mean_duration_h": float(np.mean(k_runs)) if k_runs else np.nan,
                "max_duration_h": int(max(k_runs)) if k_runs else 0,
            })
        pers_rows.append({
            "model": model_name, "asset": asset, "state": "ALL",
            "test_occupancy_pct": 100.0, "n_observations": n,
            "n_runs": len(runs),
            "median_duration_h": float(np.median([l for _, l in runs])),
            "mean_duration_h": float(np.mean([l for _, l in runs])),
            "max_duration_h": int(max(l for _, l in runs)),
            "transitions": transitions,
            "transitions_per_100_obs": round(transitions / (n - 1) * 100, 3),
        })

        st = prob_stats(p)
        mp, ent = st["max_prob"], st["entropy"]
        is_switch = np.zeros(n, dtype=bool)
        is_switch[1:] = states[1:] != states[:-1]
        conf_rows.append({
            "model": model_name, "asset": asset, "n": n,
            "mean_max_prob": float(mp.mean()),
            "median_max_prob": float(np.median(mp)),
            "pct_max_prob_below_0.50": float(np.mean(mp < 0.50) * 100),
            "pct_max_prob_below_0.60": float(np.mean(mp < 0.60) * 100),
            "pct_max_prob_below_0.70": float(np.mean(mp < 0.70) * 100),
            "mean_entropy": float(ent.mean()),
            "median_entropy": float(np.median(ent)),
            "mean_max_prob_at_switch": float(mp[is_switch].mean()),
            "mean_max_prob_no_switch": float(mp[~is_switch].mean()),
            "mean_entropy_at_switch": float(ent[is_switch].mean()),
            "mean_entropy_no_switch": float(ent[~is_switch].mean()),
            "mean_margin": float(st["margin"].mean()),
        })
    return pd.DataFrame(pers_rows), pd.DataFrame(conf_rows), probs


# ---------------------------------------------------------------------------
# Model recomputation (deterministic refits of the already-selected models)
# ---------------------------------------------------------------------------

def fixed_hmm_probs() -> dict:
    from src.experiments.hmm_experiment_hourly_baseline import (
        BaselineHourlyExperiment, BaselineHourlyConfig,
    )
    from hmmlearn.hmm import GaussianHMM

    exp = BaselineHourlyExperiment(BaselineHourlyConfig())
    asset_data = exp.load_data()
    train_data, val_data, test_data = exp.split_data(asset_data)
    mean, std = exp.fit_standardizer(train_data)
    train_s = {a: exp.standardize_sequence(train_data[a], mean, std) for a in ASSETS}
    val_s = {a: exp.standardize_sequence(val_data[a], mean, std) for a in ASSETS}
    test_s = {a: exp.standardize_sequence(test_data[a], mean, std) for a in ASSETS}

    X = np.vstack([train_s[a] for a in ASSETS] + [val_s[a] for a in ASSETS])
    lengths = [len(train_s[a]) for a in ASSETS] + [len(val_s[a]) for a in ASSETS]
    model = GaussianHMM(
        n_components=4, covariance_type="diag",
        n_iter=exp.cfg.n_iter, tol=exp.cfg.tol,
        random_state=exp.cfg.random_seed, init_params="stmc",
    )
    model.fit(X, lengths=lengths)
    print(f"Fixed HMM refit: converged={model.monitor_.converged}, "
          f"iters={model.monitor_.iter}")

    probs = {}
    for a in ASSETS:
        f_train = exp._filter_sequence(model, train_s[a])
        f_val = exp._filter_sequence(model, val_s[a],
                                     initial_filtered=f_train[-1])
        f_test = exp._filter_sequence(model, test_s[a],
                                      initial_filtered=f_val[-1])
        probs[a] = f_test
    return probs


def gmm_probs() -> dict:
    from src.experiments.gmm_experiment_hourly import (
        GMMThesisExperiment, GMMExperimentConfig,
    )

    exp = GMMThesisExperiment(GMMExperimentConfig())
    asset_data = exp.load_data()
    train_data, val_data, test_data = exp.split_data(asset_data)
    means, stds = exp.fit_standardizer(train_data)

    X = np.vstack([
        exp.standardize_sequence(train_data[a], means, stds) for a in ASSETS
    ] + [
        exp.standardize_sequence(val_data[a], means, stds) for a in ASSETS
    ])
    # Selected config: 4 components / full; best non-degenerate refit seed
    # = 20260910 (see gmm_refit_candidate_stats.csv, BIC 239435.05).
    model = GaussianMixture(
        n_components=4, covariance_type="full",
        max_iter=exp.cfg.max_iter, random_state=20260910,
        init_params="k-means++",
    )
    model.fit(X)
    print(f"GMM refit: converged={model.converged_}, "
          f"iters={model.n_iter_}, weights={model.weights_.round(4)}")

    probs = {}
    for a in ASSETS:
        X_test = exp.standardize_sequence(test_data[a], means, stds)
        probs[a] = model.predict_proba(X_test)
    return probs


# ---------------------------------------------------------------------------

def main() -> None:
    common = _common_price_series()

    # ---- Optimized HMM (reference, from saved forecast CSVs) ----
    opt_probs, opt_assign = {}, {}
    for a in ASSETS:
        df = pd.read_csv(OPT_DIR / "forecasts" / f"{a}_test_forecasts.csv")
        cols = [f"filtered_prob_state_{k}" for k in range(1, 7)]
        p = df[cols].to_numpy(dtype=float)
        opt_probs[a] = p
        opt_assign[a] = p.argmax(axis=1) + 1
    opt_pers, opt_conf, _ = assignment_stats(
        "Optimized HMM (6-state)", opt_probs, 6)

    # ---- Fixed HMM ----
    print("\n=== Fixed HMM ===")
    fix_probs = fixed_hmm_probs()
    fix_pers, fix_conf, _ = assignment_stats(
        "Fixed HMM (4-state)", fix_probs, 4)
    fix_out = FIX_DIR / "regime_analysis"
    fix_out.mkdir(parents=True, exist_ok=True)
    fix_pers.to_csv(fix_out / "regime_persistence.csv", index=False)
    fix_conf.to_csv(fix_out / "posterior_confidence.csv", index=False)

    # ---- GMM ----
    print("\n=== GMM ===")
    gmm_p = gmm_probs()
    gmm_pers, gmm_conf, _ = assignment_stats(
        "GMM (4-component)", gmm_p, 4)
    gmm_out = GMM_DIR / "regime_analysis"
    gmm_out.mkdir(parents=True, exist_ok=True)
    gmm_pers.to_csv(gmm_out / "regime_persistence.csv", index=False)
    gmm_conf.to_csv(gmm_out / "posterior_confidence.csv", index=False)

    # Sanity check: GMM argmax should match saved test assignments
    assign_csv = pd.read_csv(GMM_DIR / "results" / "gmm_test_assignments.csv")
    mism = 0
    for a in ASSETS:
        sub = assign_csv[assign_csv["asset"] == a].sort_values("timestamp")
        saved = sub["component"].to_numpy() + 1
        mine = gmm_p[a].argmax(axis=1) + 1
        mism += int(np.sum(saved != mine))
    print(f"GMM argmax vs saved assignments mismatches: {mism}")

    # ---- Combined CSVs ----
    all_pers = pd.concat([opt_pers, fix_pers, gmm_pers], ignore_index=True)
    all_pers.to_csv(BASE / "regime_model_comparison.csv", index=False)
    all_conf = pd.concat([opt_conf, fix_conf, gmm_conf], ignore_index=True)
    all_conf.to_csv(BASE / "regime_confidence_comparison.csv", index=False)

    # ---- Figures ----
    fix_assign = {a: fix_probs[a].argmax(axis=1) + 1 for a in ASSETS}
    gmm_assign = {a: gmm_p[a].argmax(axis=1) + 1 for a in ASSETS}
    fix_stats = {a: prob_stats(fix_probs[a]) for a in ASSETS}
    gmm_stats = {a: prob_stats(gmm_p[a]) for a in ASSETS}

    print("\nGenerating figures...")
    figure_timeline(
        common, fix_assign, 4, STATE_COLORS_4,
        "Fixed HMM: Out-of-Sample Regime Assignments (4-state/diag)",
        FIX_DIR / "thesis_reporting" / "hmm_fixed_regime_timeline.png",
        "State")
    figure_confidence(
        common, fix_stats, fix_assign, 4, STATE_COLORS_4,
        "Fixed HMM: Posterior Confidence of Filtered State Assignments",
        FIX_DIR / "thesis_reporting" / "hmm_fixed_posterior_confidence.png")

    figure_timeline(
        common, gmm_assign, 4, STATE_COLORS_4,
        "GMM: Out-of-Sample Component Assignments (4-component/full)",
        GMM_DIR / "thesis_reporting" / "gmm_component_timeline.png",
        "Comp.", legend_y=0.04)
    figure_confidence(
        common, gmm_stats, gmm_assign, 4, STATE_COLORS_4,
        "GMM: Posterior Confidence of Component Assignments",
        GMM_DIR / "thesis_reporting" / "gmm_posterior_confidence.png")

    # ---- Interpretation markdown ----
    write_interpretation(all_pers, all_conf)
    print("\nDone.")


def write_interpretation(pers: pd.DataFrame, conf: pd.DataFrame) -> None:
    def row(model, asset):
        return pers[(pers.model == model) & (pers.asset == asset)
                    & (pers.state == "ALL")].iloc[0]

    lines = [
        "# Comparative Regime-Assignment Analysis",
        "",
        "Models: Optimized HMM (6-state/full), Fixed HMM (4-state/diag),",
        "GMM (4-component/full). Same test period (2025-08-07 to",
        "2026-01-01), same assets, same timestamps.",
        "",
        "HMM assignments = argmax of causal filtered probabilities",
        "P(S_t|O_1:t). GMM assignments = argmax of contemporaneous",
        "posterior responsibilities (non-temporal; no transition structure).",
        "",
        "## Switching frequency (transitions per 100 test observations)",
        "",
        "| Model | BTC | ETH | LTC |",
        "|---|---|---|---|",
    ]
    for model in ["Optimized HMM (6-state)", "Fixed HMM (4-state)",
                  "GMM (4-component)"]:
        vals = [f"{row(model, a)['transitions_per_100_obs']:.1f}"
                for a in ASSETS]
        lines.append(f"| {model} | {vals[0]} | {vals[1]} | {vals[2]} |")

    lines += [
        "",
        "## Mean maximum posterior probability",
        "",
        "| Model | BTC | ETH | LTC |",
        "|---|---|---|---|",
    ]
    for model in ["Optimized HMM (6-state)", "Fixed HMM (4-state)",
                  "GMM (4-component)"]:
        vals = []
        for a in ASSETS:
            c = conf[(conf.model == model) & (conf.asset == a)].iloc[0]
            vals.append(f"{c['mean_max_prob']:.3f}")
        lines.append(f"| {model} | {vals[0]} | {vals[1]} | {vals[2]} |")

    lines += [
        "",
        "## Interpretation notes",
        "",
        "- HMM switching rates measure Markov-state persistence; the GMM",
        "  figure shows consecutive-assignment changes of an independent",
        "  per-observation classifier and is NOT comparable as a persistence",
        "  measure (no transition matrix exists).",
        "- State/component identifiers are model-specific and must not be",
        "  equated across models.",
        "",
    ]
    (BASE / "regime_model_comparison.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
