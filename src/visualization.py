from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing import SPEND_COLS

plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25})


def plot_eda_overview(df: pd.DataFrame, save_path: Path) -> None:
    """Save 2x2 EDA dashboard: Income, Total Spend, Category Spend, and Correlations."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    axes[0, 0].hist(df["Income"], bins=30, color="#2E86AB", edgecolor="white")
    axes[0, 0].set_title("Household Income Distribution")
    axes[0, 0].set_xlabel("Annual Income")
    axes[0, 0].set_ylabel("Customers")

    axes[0, 1].hist(df["Total_Spend"], bins=30, color="#F18F01", edgecolor="white")
    axes[0, 1].set_title("Total Multi-Category Spend Distribution")
    axes[0, 1].set_xlabel("Total Spend")
    axes[0, 1].set_ylabel("Customers")

    cat_means = df[SPEND_COLS].mean().sort_values(ascending=True)
    axes[1, 0].barh(cat_means.index, cat_means.values, color="#3B6978")
    axes[1, 0].set_title("Average Spend per Product Category")
    axes[1, 0].set_xlabel("Mean Amount Spent")

    corr_cols = [
        "Income",
        "Total_Spend",
        "Total_Purchases",
        "Recency",
        "NumWebVisitsMonth",
        "Household_Size",
    ]
    corr = df[corr_cols].corr()
    im = axes[1, 1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    axes[1, 1].set_xticks(range(len(corr_cols)))
    axes[1, 1].set_yticks(range(len(corr_cols)))
    axes[1, 1].set_xticklabels(corr_cols, rotation=35, ha="right", fontsize=8)
    axes[1, 1].set_yticklabels(corr_cols, fontsize=8)
    axes[1, 1].set_title("Key Feature Correlation Matrix")
    axes[1, 1].grid(False)
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_k_selection(metrics_df: pd.DataFrame, save_path: Path) -> None:
    """Plot Elbow Method (Inertia) and Silhouette Score side-by-side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(metrics_df["k"], metrics_df["inertia"], marker="o", color="#1B4965")
    axes[0].set_title("Elbow Method (Within-Cluster SSE)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(metrics_df["k"], metrics_df["silhouette"], marker="s", color="#D95D39")
    axes[1].set_title("Silhouette Score vs. k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_pca_clusters(
    coords: np.ndarray,
    labels: np.ndarray,
    persona_map: dict[int, str],
    explained_var: np.ndarray,
    save_path: Path,
) -> None:
    """Plot 2D PCA projection colored by business persona."""
    fig, ax = plt.subplots(figsize=(9, 6.5))
    colors = ["#1B998B", "#E84855", "#2D3047", "#F4A261", "#6D597A"]

    for idx, cid in enumerate(sorted(np.unique(labels))):
        mask = labels == cid
        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=28,
            alpha=0.72,
            color=colors[idx % len(colors)],
            label=persona_map.get(cid, f"Cluster {cid}"),
        )

    ax.set_title("Customer Segments Projected onto Top 2 Principal Components")
    ax.set_xlabel(f"PC1 ({explained_var[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained_var[1] * 100:.1f}% variance)")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_cohort_profiles(profile_df: pd.DataFrame, save_path: Path) -> None:
    """Plot min-max normalized cohort averages to contrast spending, frequency, and recency."""
    metrics = ["Income", "Total_Spend", "Total_Purchases", "Recency", "NumWebVisitsMonth"]
    sub = profile_df[metrics]
    norm = (sub - sub.min()) / (sub.max() - sub.min() + 1e-9)

    x = np.arange(len(metrics))
    width = 0.8 / len(norm)
    fig, ax = plt.subplots(figsize=(11, 5.5))

    for i, (persona, row) in enumerate(norm.iterrows()):
        ax.bar(x + i * width, row.values, width=width, label=persona)

    ax.set_title("Relative Behavioral Profile Across Customer Cohorts (Normalized 0-1)")
    ax.set_xticks(x + width * (len(norm) - 1) / 2)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("Relative Cohort Score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
