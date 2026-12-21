from __future__ import annotations
"""
Generate the out-of-sample HMM regime timeline figure.

Three stacked panels (BTC-USD, ETH-USD, LTC-USD) over the test period:
- upper trace: log-price index reconstructed from realized log returns
- lower strip: decoded regime state (argmax of filtered probabilities)

Assignments are retrospective descriptions of filtered state probabilities
P(S_t | O_1:t); they are not real-time trading signals.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FORECAST_DIR = PROJECT_ROOT / "reports" / "hmm_experiment_hourly" / "forecasts"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "hmm_experiment_hourly" / "thesis_reporting"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = ["BTC-USD", "ETH-USD", "LTC-USD"]
N_STATES = 6

# Distinct, colorblind-aware-ish palette for the six states
STATE_COLORS = [
    "#2166ac",  # 1 blue
    "#67a9cf",  # 2 light blue
    "#d6604d",  # 3 red
    "#f4a582",  # 4 light red
    "#4dac26",  # 5 green
    "#b8e186",  # 6 light green
]


def load_asset(asset: str) -> pd.DataFrame:
    df = pd.read_csv(FORECAST_DIR / f"{asset}_test_forecasts.csv")
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)

    prob_cols = [c for c in df.columns if c.startswith("filtered_prob_state_")]
    prob_cols = sorted(prob_cols, key=lambda c: int(c.rsplit("_", 1)[1]))
    df["state"] = df[prob_cols].to_numpy().argmax(axis=1) + 1

    # Reconstruct a normalized price index from realized log returns
    df["log_price_index"] = df["actual_return"].cumsum()
    df["log_price_index"] -= df["log_price_index"].iloc[0]
    return df


def main() -> None:
    data = {a: load_asset(a) for a in ASSETS}

    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(12, 10))
    gs = GridSpec(6, 1, height_ratios=[2.2, 0.7, 2.2, 0.7, 2.2, 0.7], hspace=0.08)

    cmap = ListedColormap(STATE_COLORS)
    cmap.set_bad("white")

    for idx, asset in enumerate(ASSETS):
        df = data[asset]
        ax_price = fig.add_subplot(gs[idx * 2])
        ax_state = fig.add_subplot(gs[idx * 2 + 1], sharex=ax_price)

        # Price index trace
        ax_price.plot(df["date"], df["log_price_index"], color="black", lw=0.8)
        ax_price.set_ylabel(f"{asset}\nlog price index", fontsize=9)
        ax_price.tick_params(labelsize=8)
        ax_price.grid(alpha=0.3)

        # State strip: one row per time step
        states = df["state"].to_numpy()
        im = ax_state.imshow(
            states.reshape(1, -1),
            aspect="auto",
            cmap=cmap,
            vmin=1, vmax=N_STATES,
            extent=[df["date"].iloc[0], df["date"].iloc[-1], 0.4, 1.6],
            interpolation="nearest",
        )
        ax_state.set_yticks([1.0])
        ax_state.set_yticklabels(["State"])
        ax_state.set_ylim(0.4, 1.6)
        ax_state.tick_params(labelsize=8)
        ax_state.set_ylabel("regime", fontsize=8)

        # Boundary lines between distinct states
        change = np.where(np.diff(states) != 0)[0]
        for c in change:
            ax_state.axvline(df["date"].iloc[c + 1], color="white", lw=0.4, alpha=0.8)

        if idx == len(ASSETS) - 1:
            ax_state.set_xlabel("Date (UTC)", fontsize=9)
        else:
            ax_state.tick_params(labelbottom=False)
            ax_price.tick_params(labelbottom=False)

    # Shared legend for the six states
    handles = [
        Patch(facecolor=STATE_COLORS[s - 1], edgecolor="black", label=f"State {s}")
        for s in range(1, N_STATES + 1)
    ]
    fig.legend(
        handles=handles, loc="lower center", ncol=6,
        fontsize=9, frameon=False,
        title="Decoded regime (argmax filtered probability)",
        title_fontsize=9,
    )

    fig.suptitle(
        "Out-of-Sample HMM Regime Assignments (Optimized HMM, test period)",
        fontsize=12,
    )
    fig.text(
        0.5, 0.005,
        "Retrospective description of filtered state probabilities "
        "P(S_t | O_1:t); trading and forecasting use the same filtered "
        "probabilities causally. State 3 has no test-period assignments.",
        ha="center", fontsize=8, style="italic",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    out = OUTPUT_DIR / "hmm_regime_timeline.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
