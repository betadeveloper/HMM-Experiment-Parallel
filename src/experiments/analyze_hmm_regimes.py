from __future__ import annotations
"""
Regime persistence, posterior-confidence and state-occupancy analysis for
the optimized six-state hourly HMM (out-of-sample test period).

Reads the existing test forecast CSVs (which already contain the causal
filtered probabilities P(S_t | O_1:t)) and the fitted transition matrix.
All calculations are descriptive: no model is refit, no parameter is
changed, and no test observation influences any fitted quantity.

Outputs (under reports/hmm_experiment_hourly/regime_analysis/):
  - regime_persistence.csv
  - posterior_confidence.csv
  - theoretical_vs_empirical_duration.csv
  - state3_investigation.csv
  - viterbi_comparison.csv            (retrospective only, non-causal)
  - regime_analysis_report.md
Figures (under thesis_reporting/):
  - hmm_regime_timeline.png           (improved Figure A)
  - hmm_posterior_confidence.png      (Figure B)
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXP_DIR = PROJECT_ROOT / "reports" / "hmm_experiment_hourly"
FORECAST_DIR = EXP_DIR / "forecasts"
RESULT_DIR = EXP_DIR / "results"
REGIME_DIR = EXP_DIR / "regimes"
OUT_DIR = EXP_DIR / "regime_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = EXP_DIR / "thesis_reporting"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = ["BTC-USD", "ETH-USD", "LTC-USD"]
N_STATES = 6
STATE_COLORS = [
    "#2166ac", "#67a9cf", "#d6604d", "#f4a582", "#4dac26", "#b8e186",
]
PROB_COLS = [f"filtered_prob_state_{k}" for k in range(1, N_STATES + 1)]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_forecasts() -> dict:
    data = {}
    for asset in ASSETS:
        df = pd.read_csv(FORECAST_DIR / f"{asset}_test_forecasts.csv")
        df["date"] = pd.to_datetime(df["date"], utc=True)
        df = df.sort_values("date").reset_index(drop=True)
        probs = df[PROB_COLS].to_numpy(dtype=float)
        df["state"] = probs.argmax(axis=1) + 1
        df["max_prob"] = probs.max(axis=1)
        s = np.sort(probs, axis=1)
        df["margin"] = s[:, -1] - s[:, -2]
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.where(probs > 0, np.log(probs), 0.0)
        df["entropy"] = -(probs * logp).sum(axis=1)
        df["log_price_index"] = df["actual_return"].cumsum()
        df["log_price_index"] -= df["log_price_index"].iloc[0]
        data[asset] = df
    return data


def runs_of(states: np.ndarray) -> list:
    """Return list of (state, length) runs; boundary runs kept as censored."""
    runs = []
    start = 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[start]:
            runs.append((int(states[start]), i - start))
            start = i
    return runs


# ---------------------------------------------------------------------------
# 1-2. Persistence statistics
# ---------------------------------------------------------------------------

def persistence_table(data: dict) -> pd.DataFrame:
    rows = []
    for asset, df in data.items():
        states = df["state"].to_numpy()
        n = len(states)
        runs = runs_of(states)
        transitions = int(np.sum(states[1:] != states[:-1]))
        for k in range(1, N_STATES + 1):
            k_runs = [l for s, l in runs if s == k]
            occ = float(np.mean(states == k)) * 100.0
            rows.append({
                "asset": asset,
                "state": k,
                "test_occupancy_pct": round(occ, 4),
                "n_observations": int(np.sum(states == k)),
                "n_runs": len(k_runs),
                "median_duration_h": float(np.median(k_runs)) if k_runs else np.nan,
                "mean_duration_h": float(np.mean(k_runs)) if k_runs else np.nan,
                "max_duration_h": int(max(k_runs)) if k_runs else 0,
            })
        rows.append({
            "asset": asset,
            "state": "ALL",
            "test_occupancy_pct": 100.0,
            "n_observations": n,
            "n_runs": len(runs),
            "median_duration_h": float(np.median([l for _, l in runs])),
            "mean_duration_h": float(np.mean([l for _, l in runs])),
            "max_duration_h": int(max(l for _, l in runs)),
            "transitions": transitions,
            "transitions_per_100_obs": round(transitions / (n - 1) * 100, 3),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Posterior confidence
# ---------------------------------------------------------------------------

def confidence_table(data: dict) -> tuple:
    rows = []
    detail = []
    for asset, df in data.items():
        mp = df["max_prob"].to_numpy()
        ent = df["entropy"].to_numpy()
        states = df["state"].to_numpy()
        is_switch = np.zeros(len(states), dtype=bool)
        is_switch[1:] = states[1:] != states[:-1]

        row = {
            "asset": asset,
            "n": len(df),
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
            "mean_margin": float(df["margin"].mean()),
        }
        rows.append(row)
        detail.append(df[["date", "state", "max_prob", "margin", "entropy"]]
                      .assign(asset=asset, is_switch=is_switch))
    return pd.DataFrame(rows), pd.concat(detail, ignore_index=True)


# ---------------------------------------------------------------------------
# 4. Theoretical vs empirical durations
# ---------------------------------------------------------------------------

def duration_comparison(persist: pd.DataFrame) -> pd.DataFrame:
    A = pd.read_csv(REGIME_DIR / "transition_matrix.csv", index_col=0)
    A.index = [int(i.replace("S", "")) for i in A.index]
    A.columns = [int(c.replace("S", "")) for c in A.columns]
    A = A.sort_index()

    theo = {k: 1.0 / (1.0 - A.loc[k, k]) for k in range(1, N_STATES + 1)}

    pooled = persist[persist["state"] != "ALL"].groupby("state").agg(
        mean_duration_h=("mean_duration_h", "mean"),
        median_duration_h=("median_duration_h", "mean"),
    )
    rows = []
    for k in range(1, N_STATES + 1):
        emp_mean = float(pooled.loc[k, "mean_duration_h"]) if k in pooled.index else np.nan
        emp_med = float(pooled.loc[k, "median_duration_h"]) if k in pooled.index else np.nan
        rows.append({
            "state": k,
            "self_transition_A_kk": float(A.loc[k, k]),
            "theoretical_expected_duration_h": theo[k],
            "empirical_mean_duration_h_pooled_assets": emp_mean,
            "empirical_median_duration_h_pooled_assets": emp_med,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. State 3 investigation
# ---------------------------------------------------------------------------

def state3_investigation(data: dict) -> pd.DataFrame:
    chars = pd.read_csv(REGIME_DIR / "state_characteristics.csv")
    chars = chars.set_index("state")
    A = pd.read_csv(REGIME_DIR / "transition_matrix.csv", index_col=0)
    A.index = [int(i.replace("S", "")) for i in A.index]
    A.columns = [int(c.replace("S", "")) for c in A.columns]
    A = A.sort_index()

    k = 3
    row = chars.loc[k]
    trans_in = A.loc[:, k].sum() - A.loc[k, k]
    trans_out = 1.0 - A.loc[k, k]

    p3_stats = []
    for asset, df in data.items():
        p3 = df[PROB_COLS[k - 1]].to_numpy()
        sorted_p = np.sort(df[PROB_COLS].to_numpy(), axis=1)
        runner_up = sorted_p[:, -2] == p3  # state3 was second-best
        p3_stats.append({
            "asset": asset,
            "mean_posterior_state3": float(p3.mean()),
            "max_posterior_state3": float(p3.max()),
            "pct_obs_p3_above_0.10": float(np.mean(p3 > 0.10) * 100),
            "pct_obs_p3_argmax": float(np.mean(df["state"] == k) * 100),
            "pct_obs_p3_runner_up": float(np.mean(runner_up) * 100),
        })

    summary = {
        "state": k,
        "train_observations": int(row["training_observations"]),
        "train_occupancy": float(row["occupancy"]),
        "train_mean_log_return": float(row["mean_log_return"]),
        "train_return_volatility": float(row["return_volatility"]),
        "self_transition_A_kk": float(A.loc[k, k]),
        "expected_duration_h_model": float(row["expected_duration_hours"]),
        "dominant_outgoing_state": int(A.loc[k].idxmax()),
        "P_outgoing_to_S5": float(A.loc[k, 5]),
        "incoming_prob_mass_excl_self": float(trans_in),
    }
    return pd.DataFrame([summary] + p3_stats)


# ---------------------------------------------------------------------------
# 7. Viterbi retrospective comparison (non-causal)
# ---------------------------------------------------------------------------

def viterbi_comparison() -> pd.DataFrame:
    """Refit the identical final model (same seed/config) and Viterbi-decode
    each test sequence. RETROSPECTIVE ONLY: uses the full test sequence."""
    from hmmlearn.hmm import GaussianHMM
    from src.experiments.hmm_experiment_hourly import (
        HourlyThesisExperiment, HourlyExperimentConfig,
    )

    exp = HourlyThesisExperiment(HourlyExperimentConfig())
    asset_data = exp.load_data()
    train_data, val_data, test_data = exp.create_split(asset_data)
    mean, std = exp.fit_standardizer(train_data)
    train_scaled = exp.transform_data(train_data, mean, std)
    val_scaled = exp.transform_data(val_data, mean, std)
    test_scaled = exp.transform_data(test_data, mean, std)

    combined = {
        a: np.vstack([train_scaled[a], val_scaled[a]]) for a in exp.assets
    }
    X, lengths = exp.stack_sequences(combined)
    model = GaussianHMM(
        n_components=6, covariance_type="full",
        n_iter=exp.cfg.n_iter, tol=exp.cfg.tol,
        random_state=20260913, init_params="stmc",
    )
    model.fit(X, lengths=lengths)
    print(f"Refit for Viterbi: converged={model.monitor_.converged}, "
          f"iters={model.monitor_.iter}")

    rows = []
    for asset in exp.assets:
        _, vit_states = model.decode(test_scaled[asset])
        vit_states = vit_states + 1
        n = len(vit_states)
        vit_switches = int(np.sum(vit_states[1:] != vit_states[:-1]))
        vit_runs = runs_of(vit_states)
        rows.append({
            "asset": asset,
            "viterbi_switches": vit_switches,
            "viterbi_transitions_per_100": round(vit_switches / (n - 1) * 100, 3),
            "viterbi_n_runs": len(vit_runs),
            "viterbi_mean_run_h": float(np.mean([l for _, l in vit_runs])),
            "viterbi_median_run_h": float(np.median([l for _, l in vit_runs])),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def figure_a(data: dict) -> Path:
    fig = plt.figure(figsize=(12, 10))
    gs = GridSpec(6, 1, height_ratios=[2.0, 0.9, 2.0, 0.9, 2.0, 0.9], hspace=0.10)
    cmap = ListedColormap(STATE_COLORS)
    cmap.set_bad("white")

    for idx, asset in enumerate(ASSETS):
        df = data[asset]
        ax_price = fig.add_subplot(gs[idx * 2])
        ax_state = fig.add_subplot(gs[idx * 2 + 1], sharex=ax_price)

        ax_price.plot(df["date"], df["log_price_index"], color="black", lw=0.8)
        ax_price.set_ylabel(f"{asset}\nlog price index", fontsize=9)
        ax_price.tick_params(labelsize=8, labelbottom=False)
        ax_price.grid(alpha=0.3)

        states = df["state"].to_numpy()
        ax_state.imshow(
            states.reshape(1, -1), aspect="auto", cmap=cmap,
            vmin=1, vmax=N_STATES,
            extent=[df["date"].iloc[0], df["date"].iloc[-1], 0.4, 1.6],
            interpolation="nearest",
        )
        ax_state.set_yticks([1.0])
        ax_state.set_yticklabels(["State"])
        ax_state.set_ylim(0.4, 1.6)
        ax_state.margins(x=0.015)
        ax_state.tick_params(labelsize=8)
        ax_state.set_ylabel("regime", fontsize=8)

        for c in np.where(np.diff(states) != 0)[0]:
            ax_state.axvline(df["date"].iloc[c + 1], color="white", lw=0.4, alpha=0.8)

        if idx == len(ASSETS) - 1:
            ax_state.set_xlabel("Date (UTC)", fontsize=9)
        else:
            ax_state.tick_params(labelbottom=False)

    handles = [Patch(facecolor=STATE_COLORS[s - 1], edgecolor="black",
                     label=f"State {s}") for s in range(1, N_STATES + 1)]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=9,
               frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle("Out-of-Sample HMM Regime Assignments "
                 "(Optimized HMM, test period)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out = REPORT_DIR / "hmm_regime_timeline.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    return out


def figure_b(data: dict) -> Path:
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=False)
    cmap = ListedColormap(STATE_COLORS)
    cmap.set_bad("white")

    for idx, asset in enumerate(ASSETS):
        df = data[asset]
        ax = axes[idx]

        # confidence area
        ax.fill_between(df["date"], df["max_prob"], color="#d6604d", alpha=0.35,
                        label="max filtered prob")
        ax.plot(df["date"], df["max_prob"], color="#d6604d", lw=0.6)
        for thr, ls in [(0.5, ":"), (0.7, "--")]:
            ax.axhline(thr, color="gray", lw=0.6, ls=ls)

        # state strip on twin axis
        ax2 = ax.twinx()
        states = df["state"].to_numpy()
        ax2.imshow(states.reshape(1, -1), aspect="auto", cmap=cmap,
                   vmin=1, vmax=N_STATES,
                   extent=[df["date"].iloc[0], df["date"].iloc[-1], 0, 1],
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

    fig.suptitle("Posterior Confidence of Filtered State Assignments "
                 "(test period)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out = REPORT_DIR / "hmm_posterior_confidence.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _md(df: pd.DataFrame, float_fmt: str = "{:.4f}") -> str:
    """Minimal DataFrame -> markdown table (no tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(float_fmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n\n"


def write_report(persist, conf, dur, s3, vit) -> Path:
    p = OUT_DIR / "regime_analysis_report.md"
    with open(p, "w") as f:
        f.write("# Optimized HMM: Out-of-Sample Regime Analysis\n\n")
        f.write("Model: 6-state / full covariance, refit on train+validation "
                "(seed 20260913). Test period: 2025-08-07 to 2026-01-01, "
                "n = 3,504 per asset (3,503 aligned forecast origins).\n\n")
        f.write("All state assignments are argmax of causal filtered "
                "probabilities P(S_t | O_1:t); each asset is filtered as an "
                "independent sequence warm-started from the preceding "
                "segment's final posterior.\n\n")

        f.write("## Regime persistence (see regime_persistence.csv)\n\n")
        summ = persist[persist["state"] == "ALL"][
            ["asset", "n_runs", "transitions", "transitions_per_100_obs",
             "median_duration_h", "mean_duration_h"]]
        f.write(_md(summ) + "\n\n")

        f.write("## Posterior confidence (see posterior_confidence.csv)\n\n")
        f.write(_md(conf) + "\n\n")

        f.write("## Theoretical vs empirical durations "
                "(see theoretical_vs_empirical_duration.csv)\n\n")
        f.write("D_k = 1/(1 - A_kk) from the fitted transition matrix vs "
                "empirical run durations on test assignments.\n\n")
        f.write(_md(dur) + "\n\n")

        f.write("## State 3 investigation (see state3_investigation.csv)\n\n")
        f.write(_md(s3) + "\n\n")

        if vit is not None:
            f.write("## Viterbi retrospective comparison "
                    "(NON-CAUSAL - see viterbi_comparison.csv)\n\n")
            f.write(_md(vit) + "\n\n")
            f.write("Viterbi decoding uses the complete test sequence and "
                    "is reported only as a retrospective contrast; it is "
                    "not used for forecasting, trading or any decision.\n\n")

        f.write("## Inputs\n\n")
        f.write("- Script: src/experiments/analyze_hmm_regimes.py\n")
        f.write("- Forecasts: reports/hmm_experiment_hourly/forecasts/"
                "{asset}_test_forecasts.csv\n")
        f.write("- Transition matrix: reports/hmm_experiment_hourly/regimes/"
                "transition_matrix.csv\n")
        f.write("- State characteristics: reports/hmm_experiment_hourly/"
                "regimes/state_characteristics.csv\n")
        f.write("- Model: reports/hmm_experiment_hourly/results/"
                "final_model_info.json (6-state/full, train+val refit)\n")
    return p


# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading test forecasts...")
    data = load_forecasts()

    persist = persistence_table(data)
    persist.to_csv(OUT_DIR / "regime_persistence.csv", index=False)
    print(persist[persist["state"] == "ALL"].to_string(index=False))

    conf, conf_detail = confidence_table(data)
    conf.to_csv(OUT_DIR / "posterior_confidence.csv", index=False)
    conf_detail.to_csv(OUT_DIR / "posterior_confidence_detail.csv",
                       index=False)
    print(conf.to_string(index=False))

    dur = duration_comparison(persist)
    dur.to_csv(OUT_DIR / "theoretical_vs_empirical_duration.csv",
               index=False)
    print(dur.to_string(index=False))

    s3 = state3_investigation(data)
    s3.to_csv(OUT_DIR / "state3_investigation.csv", index=False)
    print(s3.to_string(index=False))

    print("\nViterbi retrospective comparison (requires model refit)...")
    try:
        vit = viterbi_comparison()
        vit.to_csv(OUT_DIR / "viterbi_comparison.csv", index=False)
        print(vit.to_string(index=False))
    except Exception as exc:
        print(f"Viterbi comparison failed: {exc}")
        vit = None

    print("\nGenerating figures...")
    fA = figure_a(data)
    fB = figure_b(data)
    print(f"  {fA}")
    print(f"  {fB}")

    report = write_report(persist, conf, dur, s3, vit)
    print(f"Report: {report}")


if __name__ == "__main__":
    main()
