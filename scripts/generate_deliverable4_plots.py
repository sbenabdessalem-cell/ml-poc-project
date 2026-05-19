"""
Generate the three plots required for Deliverable 4.

Outputs:
- plots/plot_original_target_distribution.png
- plots/plot_engineered_engagement_score.png
- plots/plot_model_macro_f1_comparison.png

Each plot is a self-contained function. The script is idempotent and safe
to re-run; figures are overwritten in place. Random state is fixed to 42.

Designed to be invoked either standalone (`python scripts/generate_deliverable4_plots.py`)
or from `scripts/main.py` as part of the full pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Make `src.*` importable regardless of the working directory.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CLASSES,
    METRICS_FILE,
    PLOT_ENGINEERED,
    PLOT_MODELS,
    PLOT_ORIGINAL,
    TARGET_COL,
)
from src.data import load_engineered, load_original  # noqa: E402
from src.metrics import compute_all_metrics  # noqa: E402

# ---------------------------------------------------------------------------
# Visual style
# ---------------------------------------------------------------------------
sns.set_theme(style="white", context="paper")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "figure.dpi": 100,  # dpi at display; saved at 300 below.
})

# Consistent palette mapping each class to a color (re-used across plots).
CLASS_PALETTE = {
    "Casual Dating":            "#E07A5F",
    "Long-term Relationship":   "#3D5A80",
    "Friendship":               "#81B29A",
    "Marriage":                 "#F2CC8F",
}

MODEL_PALETTE = {
    "Logistic Regression": "#3D5A80",
    "Random Forest":       "#81B29A",
    "Gradient Boosting":   "#E07A5F",
}

DPI = 300


# ---------------------------------------------------------------------------
# Plot 1 — Original data: target distribution
# ---------------------------------------------------------------------------
def plot_original_target_distribution(out_path: Path = PLOT_ORIGINAL) -> Path:
    """Bar chart of the four target classes with counts and percentages.

    Why this plot
    -------------
    A relationship-intent classifier's first question is whether the target
    is balanced enough to use macro-F1 directly (no resampling) and whether
    accuracy alone is a misleading metric. This chart answers both.
    """
    df = load_original()
    counts = df["Looking For"].value_counts().reindex(CLASSES)
    total = counts.sum()
    pcts = (counts / total * 100).round(1)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(
        range(len(CLASSES)),
        counts.values,
        color=[CLASS_PALETTE[c] for c in CLASSES],
        edgecolor="black",
        linewidth=0.6,
    )

    # Annotate each bar with count and percentage.
    for bar, count, pct in zip(bars, counts.values, pcts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.02,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    # Most-frequent-class reference line: helps the reader read the chart
    # against the "predict majority class" baseline (accuracy = top bar / n).
    ax.axhline(
        counts.max(),
        color="gray",
        linestyle=":",
        linewidth=1,
        alpha=0.6,
        label=f"Most-frequent class baseline → accuracy = {pcts.max():.1f}%",
    )

    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=15, ha="right")
    ax.set_ylabel("Number of users")
    ax.set_ylim(0, max(counts.values) * 1.25)
    ax.set_title(
        "Target distribution: 'Looking For' (n=500)\n"
        "Max/min class ratio = 1.22 → mild imbalance, macro-F1 is the right primary metric"
    )
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out_path.name}")
    return out_path


# ---------------------------------------------------------------------------
# Plot 2 — Engineered feature: engagement_score by target
# ---------------------------------------------------------------------------
def _ensure_engagement(df: pd.DataFrame) -> pd.DataFrame:
    """Compute engagement_score from raw components if absent.

    engagement = z(Swiping_History) + z(freq_ord) + z(interest_count)

    This mirrors the formula defined in Deliverable 2 so the plot can be
    regenerated even if the V2 CSV is missing the `engagement` column.
    """
    if "engagement" in df.columns:
        return df

    required = {"Swiping_History", "freq_ord", "interest_count"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(
            f"Cannot compute engagement_score: missing columns {missing}. "
            f"Available: {sorted(df.columns)}"
        )

    df = df.copy()
    for col in required:
        z = (df[col] - df[col].mean()) / df[col].std()
        df[f"_z_{col}"] = z
    df["engagement"] = (
        df["_z_Swiping_History"] + df["_z_freq_ord"] + df["_z_interest_count"]
    )
    df = df.drop(columns=[c for c in df.columns if c.startswith("_z_")])
    return df


def plot_engineered_engagement_score(out_path: Path = PLOT_ENGINEERED) -> Path:
    """Violin + boxplot overlay of engagement_score by target class.

    Why this plot
    -------------
    engagement_score is the composite behavioral feature defined in
    Deliverable 2. Visualizing its class-conditional distribution shows
    whether the engineered feature carries discriminative signal. Heavily
    overlapping distributions = weak predictive signal, which is the
    diagnostic this chart provides for the engineered V2 variant.
    """
    df = load_engineered()
    df = _ensure_engagement(df)

    fig, ax = plt.subplots(figsize=(9, 5))

    # Violin to show distribution shape, boxplot overlay for quartiles.
    sns.violinplot(
        data=df,
        x=TARGET_COL,
        y="engagement",
        hue=TARGET_COL,
        order=CLASSES,
        hue_order=CLASSES,
        palette=CLASS_PALETTE,
        inner=None,
        cut=0,
        linewidth=1,
        legend=False,
        ax=ax,
    )
    sns.boxplot(
        data=df,
        x=TARGET_COL,
        y="engagement",
        order=CLASSES,
        width=0.15,
        boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 1.2},
        medianprops={"color": "black", "linewidth": 1.5},
        whiskerprops={"color": "black"},
        capprops={"color": "black"},
        showfliers=False,
        ax=ax,
    )

    # Per-class mean as a horizontal marker, to make the (small) shifts visible.
    means = df.groupby(TARGET_COL)["engagement"].mean().reindex(CLASSES)
    for i, m in enumerate(means.values):
        ax.scatter(i, m, marker="D", color="black", zorder=10, s=30)
    ax.scatter([], [], marker="D", color="black", s=30, label="Class mean")

    ax.axhline(0, color="gray", linestyle=":", linewidth=1, alpha=0.6)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=15, ha="right")
    ax.set_ylabel("engagement_score  (z(Swiping) + z(Frequency) + z(interest_count))")
    ax.set_xlabel("")
    ax.set_title(
        "Engineered feature: engagement_score by relationship intent\n"
        "Distributions overlap heavily — engineered feature is interpretable but carries weak signal"
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out_path.name}")
    return out_path


# ---------------------------------------------------------------------------
# Plot 3 — Model performance: macro-F1 comparison
# ---------------------------------------------------------------------------
def _load_or_compute_metrics() -> pd.DataFrame:
    """Read results/model_metrics.csv if it exists; otherwise compute it."""
    if METRICS_FILE.exists():
        return pd.read_csv(METRICS_FILE)
    metrics = compute_all_metrics()
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(METRICS_FILE, index=False)
    return metrics


def plot_model_macro_f1_comparison(out_path: Path = PLOT_MODELS) -> Path:
    """Bar chart comparing macro-F1 across the three registered models.

    Why this plot
    -------------
    Macro-F1 is the project's primary metric. The plot shows test macro-F1
    against (i) the most-frequent-class baseline and (ii) the stratified
    random-guess floor of ~0.25 — both reference lines are essential for
    reading the absolute values honestly.
    """
    metrics = _load_or_compute_metrics()
    # Preserve a stable model order for the figure.
    order = ["Logistic Regression", "Random Forest", "Gradient Boosting"]
    metrics = metrics.set_index("model").reindex(order).reset_index()

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        metrics["model"],
        metrics["macro_f1"],
        color=[MODEL_PALETTE[m] for m in metrics["model"]],
        edgecolor="black",
        linewidth=0.6,
        width=0.55,
    )

    # Annotate each bar with its macro-F1 value and the train-F1 to make
    # overfitting visible at a glance.
    for bar, f1, train_f1 in zip(
        bars, metrics["macro_f1"].values, metrics["train_macro_f1"].values
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"test={f1:.3f}\ntrain={train_f1:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Reference lines: stratified random + most-frequent baseline (macro-F1).
    ax.axhline(
        0.25,
        color="red",
        linestyle="--",
        linewidth=1.2,
        alpha=0.7,
        label="Stratified random ≈ 0.25",
    )
    # Most-frequent baseline: predicts only one class, scoring 0 on the
    # other three; macro-F1 = (2·p·r / (p+r)) / 4 ≈ 0.11 on this dataset.
    ax.axhline(
        0.11,
        color="gray",
        linestyle=":",
        linewidth=1.2,
        alpha=0.7,
        label="Most-frequent baseline ≈ 0.11",
    )

    ax.set_ylabel("Macro-F1 (held-out test set)")
    ax.set_ylim(0, max(0.5, metrics["macro_f1"].max() * 1.4))
    ax.set_title(
        "Model performance — macro-F1 comparison\n"
        "All three models cluster near random; train-test gaps reveal overfitting in tree models"
    )
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out_path.name}")
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    print("Generating Deliverable 4 plots...")
    plot_original_target_distribution()
    plot_engineered_engagement_score()
    plot_model_macro_f1_comparison()
    print("Done.")


if __name__ == "__main__":
    main()
