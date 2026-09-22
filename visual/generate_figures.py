#!/usr/bin/env python3
"""
Generate figures for the V5G-Core-TS paper from the results/ folder.

Run from the repo root (the folder that contains `results/`):
    python visual/generate_figures.py

Expected layout (matches the GitHub repo):
    results/boom/n32_5T/benchmark_5gc_forecasting.csv
    results/boom/n32_5T/candidate_selection_frequency.csv
    results/boom/n32_30T/...
    results/boom/n32_T/...
    results/boom/n128_5T/...
    results/boom/n128_30T/...
    results/boom/n128_T/...
    results/ett/hourly/benchmark_5gc_forecasting.csv
    results/ett/hourly/candidate_selection_frequency.csv
    results/ett/15min/benchmark_5gc_forecasting.csv
    results/ett/15min/candidate_selection_frequency.csv
    results/synthetic/benchmark_5gc_forecasting.csv        <- synthetic has NO extra subfolder
    results/synthetic/candidate_selection_frequency.csv

Outputs (default: results/figures/, so they are covered by the same
/results/ GitHub sync filter used for this project):
    results/figures/fig_mae_grouped.png
    results/figures/fig_candidate_families.png

Both figures are sized and styled for an IEEE two-column paper: they are
meant to be placed in a \begin{figure*} (full text width, ~7.1in), with
font sizes large enough to stay legible after LaTeX scales the PNG down
to \textwidth.

benchmark_5gc_forecasting.csv columns (as written by benchmark_5gc_forecasting.py):
    model, series_id, n_predictions, mae, rmse, smape, mase, selected_candidate
    (aggregate row has series_id == "__aggregate__")

candidate_selection_frequency.csv columns:
    model, candidate, count, percentage
"""

import os
import re
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Style tuned for IEEE two-column figures (figure* spanning ~7.1in width)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 18,
    "font.family": "serif",
    "axes.titlesize": 22,
    "axes.titleweight": "bold",
    "axes.labelsize": 20,
    "axes.linewidth": 1.2,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "legend.fontsize": 17,
    "legend.title_fontsize": 18,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
})

# ---------------------------------------------------------------------------
# Dataset registry: (display label, relative path under --results-dir)
# ---------------------------------------------------------------------------
BOOM_DATASETS = [
    ("n32\n5-min",   "boom/n32_5T"),
    ("n32\n30-min",  "boom/n32_30T"),
    ("n32\nhourly",  "boom/n32_T"),
    ("n128\n5-min",  "boom/n128_5T"),
    ("n128\n30-min", "boom/n128_30T"),
    ("n128\nhourly", "boom/n128_T"),
]
OTHER_DATASETS = [
    ("ETT\nhourly", "ett/hourly"),
    ("ETT\n15-min", "ett/15min"),
    ("Synthetic",   "synthetic"),   # no extra subfolder: results/synthetic/*.csv directly
]

# 5 core models everywhere; MAE figure keeps this fixed set for comparability
# with tab:boomall / tab:ettsmall. (Synthetic also has EventAwareRidge in the
# paper table, but it is left out of the cross-dataset MAE figure so all bars
# use the same 5-model legend.)
MODELS_FOR_MAE = ["V5G-Core-TS", "Toto-2.0-4m", "GlobalBest", "SimpleEnsemble", "SeasonalNaive"]

# CSV uses "SimpleEnsembleWeighted"; display as "SimpleEnsemble" everywhere.
MODEL_NAME_MAP = {
    "SimpleEnsembleWeighted": "SimpleEnsemble",
}

MODEL_COLORS = {
    "V5G-Core-TS": "#1B6FA8",
    "Toto-2.0-4m": "#E06C1F",
    "GlobalBest": "#7B52AE",
    "SimpleEnsemble": "#1E9E77",
    "SeasonalNaive": "#8C8C8C",
}

# Raw candidate name -> family, checked in order (first match wins).
FAMILY_PATTERNS = [
    (re.compile(r"^SignedEventAwareRidge$"), "Event-aware"),
    (re.compile(r"^(Dense|Long)SignedRidge"), "Ridge"),
    (re.compile(r"^SignedSeasonalMean"), "Seasonal"),
    (re.compile(r"^SignedSeasonal$"), "Seasonal"),
    (re.compile(r"^SignedMedian"), "Median"),
    (re.compile(r"^SignedMean"), "Mean"),
    (re.compile(r"^SignedLast$"), "Last"),
    (re.compile(r"^SignedZero$"), "Zero"),
]
FAMILY_ORDER = ["Zero", "Last", "Mean", "Median", "Seasonal", "Ridge", "Event-aware", "Other"]
FAMILY_COLORS = {
    "Zero": "#999999",
    "Last": "#66C2A5",
    "Mean": "#FC8D62",
    "Median": "#8DA0CB",
    "Seasonal": "#E78AC3",
    "Ridge": "#A6D854",
    "Event-aware": "#E5C494",
    "Other": "#B3B3B3",
}


def to_family(candidate: str) -> str:
    if not isinstance(candidate, str) or not candidate.strip():
        return "Other"
    for pattern, family in FAMILY_PATTERNS:
        if pattern.match(candidate):
            return family
    return "Other"


def _find_col(df: pd.DataFrame, wanted: str, fallback_idx: int) -> str:
    if wanted in df.columns:
        return wanted
    return df.columns[fallback_idx]


def load_weighted_mae(csv_path: str) -> dict:
    """Return {display_model_name: aggregate MAE} from a per-series benchmark CSV.

    Prefers the __aggregate__ row (written directly by benchmark_5gc_forecasting.py);
    falls back to an n-weighted mean of per-series rows if no aggregate row exists.
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    col_model = _find_col(df, "model", 0)
    col_series = _find_col(df, "series_id", 1)
    col_n = "n_predictions" if "n_predictions" in df.columns else _find_col(df, "n", 2)
    col_mae = _find_col(df, "mae", 3)

    df[col_model] = df[col_model].replace(MODEL_NAME_MAP)

    is_agg = df[col_series].astype(str).str.lower().isin({"__aggregate__", "aggregate", "all"})

    result = {}
    for model, group in df.groupby(col_model):
        agg_rows = group[is_agg.loc[group.index]]
        if len(agg_rows) >= 1:
            result[model] = float(agg_rows[col_mae].iloc[0])
        else:
            per_series = group[~is_agg.loc[group.index]]
            if per_series.empty:
                continue
            weights = per_series[col_n].astype(float)
            result[model] = float((per_series[col_mae].astype(float) * weights).sum() / weights.sum())
    return result


def load_family_shares(csv_path: str) -> dict:
    """Return {family: pct} for one dataset's candidate_selection_frequency.csv
    (V5G-Core-TS router only)."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    if "model" in df.columns:
        df = df[df["model"].astype(str).str.lower() == "v5g-core-ts"]

    col_candidate = _find_col(df, "candidate", 0)
    col_pct = "percentage" if "percentage" in df.columns else ("pct" if "pct" in df.columns else None)
    col_count = "count" if "count" in df.columns else None

    df = df.copy()
    df["family"] = df[col_candidate].apply(to_family)

    if col_pct is not None:
        shares = df.groupby("family")[col_pct].sum()
        total = shares.sum()
        if total > 0 and abs(total - 100) > 1:
            shares = shares / total * 100.0
    elif col_count is not None:
        counts = df.groupby("family")[col_count].sum()
        shares = counts / counts.sum() * 100.0
    else:
        raise ValueError(f"No percentage/count column found in {csv_path}")

    return shares.to_dict()


def plot_mae_grouped(results_dir: str, out_path: str) -> None:
    all_datasets = BOOM_DATASETS + OTHER_DATASETS
    data = {}
    for label, rel_path in all_datasets:
        csv_path = os.path.join(results_dir, rel_path, "benchmark_5gc_forecasting.csv")
        if not os.path.exists(csv_path):
            print(f"[warn] missing {csv_path}, skipping")
            continue
        data[label] = load_weighted_mae(csv_path)

    if not data:
        print("[error] no benchmark_5gc_forecasting.csv files found under", results_dir)
        return

    boom_labels = [label for label, _ in BOOM_DATASETS if label in data]
    other_labels = [label for label, _ in OTHER_DATASETS if label in data]

    fig, axes = plt.subplots(
        1, 2, figsize=(16, 6.2),
        gridspec_kw={"width_ratios": [len(boom_labels) or 1, max(len(other_labels), 1) * 0.85]},
    )

    def draw_panel(ax, labels, title):
        if not labels:
            ax.set_visible(False)
            return
        n_models = len(MODELS_FOR_MAE)
        x = np.arange(len(labels))
        width = 0.82 / n_models
        for i, model in enumerate(MODELS_FOR_MAE):
            values = [data[label].get(model, np.nan) for label in labels]
            ax.bar(
                x + i * width - 0.41 + width / 2, values, width,
                label=model, color=MODEL_COLORS.get(model),
                edgecolor="white", linewidth=0.6,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=15)
        ax.set_ylabel("MAE", fontsize=20)
        ax.set_title(title, pad=12)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.margins(x=0.04)

    draw_panel(axes[0], boom_labels, "BOOM subsets")
    draw_panel(axes[1], other_labels, "ETT-small & Synthetic")

    handles, labels_ = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels_, loc="upper center", ncol=len(MODELS_FOR_MAE),
            bbox_to_anchor=(0.5, 1.12), frameon=False, fontsize=17,
        )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_candidate_families(results_dir: str, out_path: str) -> None:
    all_datasets = BOOM_DATASETS + OTHER_DATASETS
    shares_by_dataset = {}
    for label, rel_path in all_datasets:
        csv_path = os.path.join(results_dir, rel_path, "candidate_selection_frequency.csv")
        if not os.path.exists(csv_path):
            print(f"[warn] missing {csv_path}, skipping")
            continue
        shares_by_dataset[label] = load_family_shares(csv_path)

    labels = [label for label, _ in all_datasets if label in shares_by_dataset]
    if not labels:
        print("[error] no candidate_selection_frequency.csv files found under", results_dir)
        return

    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(16, 6.2))
    bottom = np.zeros(len(labels))
    bar_width = 0.62
    for family in FAMILY_ORDER:
        values = np.array([shares_by_dataset[label].get(family, 0.0) for label in labels])
        if values.sum() == 0:
            continue
        bars = ax.bar(
            x, values, bar_width, bottom=bottom, label=family,
            color=FAMILY_COLORS.get(family), edgecolor="white", linewidth=0.6,
        )
        # annotate segments large enough to hold a label
        for rect, val, base in zip(bars, values, bottom):
            if val >= 8:
                ax.text(
                    rect.get_x() + rect.get_width() / 2, base + val / 2,
                    f"{val:.0f}%", ha="center", va="center",
                    fontsize=13, color="black",
                )
        bottom += values

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=16)
    ax.set_ylabel("Selection share (%)", fontsize=20)
    ax.set_ylim(0, 100)
    ax.margins(x=0.03)

    fig.suptitle(
        "V5G-Core-TS candidate-family selection frequency by dataset",
        fontsize=22, fontweight="bold", y=0.985,
    )
    handles, labels_ = ax.get_legend_handles_labels()
    fig.legend(
        handles, labels_, loc="upper center", ncol=4,
        bbox_to_anchor=(0.5, 0.90), frameon=False, fontsize=15,
    )
    fig.subplots_adjust(top=0.68, bottom=0.12, left=0.06, right=0.98)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results",
                         help="Path to the results/ folder (default: ./results)")
    parser.add_argument("--out-dir", default="results/figures",
                         help="Where to write the PNGs (default: ./results/figures, "
                              "so they are picked up by the same /results/ sync filter)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    plot_mae_grouped(args.results_dir, os.path.join(args.out_dir, "fig_mae_grouped.png"))
    plot_candidate_families(args.results_dir, os.path.join(args.out_dir, "fig_candidate_families.png"))


if __name__ == "__main__":
    main()