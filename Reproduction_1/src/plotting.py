"""
Visualization utilities for the Malik & Jothimani (2024) reproduction study.
All figures are saved to the figures/ directory at 300 DPI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

sns.set_theme(style="whitegrid", font_scale=1.05)


def plot_target_distribution(df: pd.DataFrame, pass_threshold: int, out_path: Path) -> None:
    """Plot G3 final grade histogram with Pass/Fail threshold."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Histogram of G3
    g3 = df["G3"]
    colors = ["#d9534f" if v < pass_threshold else "#2e8b57" for v in range(0, 21)]
    counts = g3.value_counts().reindex(range(0, 21), fill_value=0)
    axes[0].bar(counts.index, counts.values, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].axvline(pass_threshold - 0.5, color="black", linestyle="--", linewidth=1.5,
                    label=f"Pass Threshold (G3 >= {pass_threshold})")
    axes[0].set_title("Distribution of Final Grade (G3)")
    axes[0].set_xlabel("Final Grade (0–20)")
    axes[0].set_ylabel("Number of Students")
    axes[0].set_xticks(range(0, 21, 2))
    axes[0].legend()

    # Pass/Fail balance
    n_fail = int((g3 < pass_threshold).sum())
    n_pass = int((g3 >= pass_threshold).sum())
    bars = axes[1].bar(["Fail (G3 < 10)", "Pass (G3 >= 10)"], [n_fail, n_pass],
                       color=["#d9534f", "#2e8b57"], edgecolor="black", width=0.55)
    for bar, val in zip(bars, [n_fail, n_pass]):
        pct = 100.0 * val / len(df)
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 10,
                     f"{val}\n({pct:.1f}%)", ha="center", va="bottom", fontweight="bold")
    axes[1].set_title("Binary Target Class Balance (N = 649)")
    axes[1].set_ylabel("Number of Students")
    axes[1].set_ylim(0, max(n_fail, n_pass) * 1.18)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_rankings(featurex_res, out_path: Path, top_n: int = 15) -> None:
    """Horizontal bar chart of top FeatureX combined importance scores."""
    scores = featurex_res.feature_scores
    items = list(scores.items())[:top_n][::-1]
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    selected_set = set(featurex_res.selected_features)
    bar_colors = ["#1f77b4" if k in selected_set else "#b0bec5" for k in labels]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh(labels, vals, color=bar_colors, edgecolor="black", linewidth=0.4)
    for bar, label in zip(bars, labels):
        freq = featurex_res.details.get("freq_counts", {}).get(label, 0)
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.3f}  (freq={freq}/3)", va="center", fontsize=8.5)

    ax.set_title("Top 15 Features by FeatureX Combined Normalized Score\n(Blue = Selected in Final FeatureX Subset)")
    ax.set_xlabel("Average Normalized Score (CHI, FI, RFE)")
    ax.set_xlim(0, max(vals) * 1.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(
    y_test: np.ndarray,
    predictions: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Grid of confusion matrices for key models on the held-out 30% test set."""
    names = list(predictions.keys())
    n = len(names)
    ncols = 3
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, name in enumerate(names):
        cm = confusion_matrix(y_test, predictions[name], labels=[0, 1])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fail", "Pass"])
        disp.plot(ax=axes_flat[idx], cmap="Blues", colorbar=False, values_format="d")
        axes_flat[idx].grid(False)
        acc = (cm[0, 0] + cm[1, 1]) / cm.sum()
        axes_flat[idx].set_title(f"{name}\n(Test Acc = {acc:.3f})", fontsize=10.5)

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.suptitle("Confusion Matrices on Held-Out Test Set (30%, n = 195)", y=1.01, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_original_vs_reproduced(comp_df: pd.DataFrame, out_path: Path) -> None:
    """Side-by-side comparison of Accuracy (matching Fig. 6) and F1-score."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    models = comp_df["Model"].tolist()
    y_pos = np.arange(len(models))
    h = 0.38

    # Accuracy
    axes[0].barh(y_pos + h / 2, comp_df["Original_Accuracy"] * 100, height=h,
                 label="Original Paper (Table 11 Avg)", color="#3b82f6", edgecolor="black", linewidth=0.4)
    axes[0].barh(y_pos - h / 2, comp_df["Reproduced_Accuracy"] * 100, height=h,
                 label="Reproduced (Full 70:30 Test)", color="#10b981", edgecolor="black", linewidth=0.4)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(models)
    axes[0].set_xlabel("Accuracy (%)")
    axes[0].set_title("Accuracy: Original Paper vs Reproduced")
    axes[0].set_xlim(50, 102)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=8.5, frameon=True)

    # F1-score
    axes[1].barh(y_pos + h / 2, comp_df["Original_F1"] * 100, height=h,
                 label="Original Paper (Table 11 Avg)", color="#3b82f6", edgecolor="black", linewidth=0.4)
    axes[1].barh(y_pos - h / 2, comp_df["Reproduced_F1"] * 100, height=h,
                 label="Reproduced (Full 70:30 Test)", color="#f59e0b", edgecolor="black", linewidth=0.4)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(models)
    axes[1].set_xlabel("F1-Score (%)")
    axes[1].set_title("F1-Score: Original Paper vs Reproduced")
    axes[1].set_xlim(50, 102)
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_table10_heatmap(t10_df: pd.DataFrame, out_path: Path) -> None:
    """Heatmap of Accuracy and Confidence Measure across FS techniques × Classifiers."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    piv_acc = t10_df.pivot(index="FS_Technique", columns="Classifier", values="Accuracy")
    piv_cm = t10_df.pivot(index="FS_Technique", columns="Classifier", values="Confidence_Measure")

    sns.heatmap(piv_acc, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.75, vmax=0.98, ax=axes[0])
    axes[0].set_title("Reproduced Table 10: Accuracy\n(FS Technique × Classifier)")

    sns.heatmap(piv_cm, annot=True, fmt=".3f", cmap="YlOrRd", vmin=0.60, vmax=0.95, ax=axes[1])
    axes[1].set_title("Reproduced Table 10: Confidence Measure\n(FS Technique × Classifier)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fs_sample_size_trends(fs_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Accuracy and Error Rate across sample sizes 100..600 (Tables 5 & 7)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    for method, grp in fs_df.groupby("FS_Method"):
        grp_s = grp.sort_values("Sample_Size")
        axes[0].plot(grp_s["Sample_Size"], grp_s["Accuracy"] * 100, marker="o", label=method, linewidth=2)
        axes[1].plot(grp_s["Sample_Size"], grp_s["Error_Rate"] * 100, marker="s", label=method, linewidth=2)

    axes[0].set_title("Reproduced Accuracy vs Sample Size (cf. Table 5)")
    axes[0].set_xlabel("Student Sample Size")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Reproduced Error Rate vs Sample Size (cf. Table 7)")
    axes[1].set_xlabel("Student Sample Size")
    axes[1].set_ylabel("Error Rate (%)")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_processing_time(time_df: pd.DataFrame, out_path: Path) -> None:
    """Side-by-side processing time comparison (cf. Fig. 5 & Fig. 7)."""
    fig, ax = plt.subplots(figsize=(9, 4.8))
    df_s = time_df.sort_values("Time_Seconds", ascending=True)
    bars = ax.barh(df_s["Model"], df_s["Time_Seconds"], color="#6366f1", edgecolor="black", linewidth=0.4)
    for bar, val in zip(bars, df_s["Time_Seconds"]):
        ax.text(bar.get_width() + 0.02 * df_s["Time_Seconds"].max(),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.3f} s", va="center", fontsize=9)
    ax.set_title("Measured Training/Evaluation Time (Reproduced Models, cf. Fig. 7)")
    ax.set_xlabel("Time Taken (seconds)")
    ax.set_xlim(0, df_s["Time_Seconds"].max() * 1.18)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_and_stability(ablation_df: pd.DataFrame, out_path: Path) -> None:
    """Compare With G1/G2 vs Without G1/G2 (early prediction) across key models."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    piv = ablation_df.pivot(index="Model", columns="Feature_Setting", values="Accuracy") * 100
    piv.plot(kind="bar", ax=ax, edgecolor="black", linewidth=0.5, width=0.72)
    ax.set_title("Ablation Study: Effect of Prior Period Grades (G1, G2) on Test Accuracy")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Model")
    ax.set_ylim(50, 102)
    ax.legend(title="Feature Setting")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_multiseed_stability(seed_df: pd.DataFrame, out_path: Path) -> None:
    """Boxplot showing Accuracy variance across 10 random 70:30 splits."""
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    order = seed_df.groupby("Model")["Accuracy"].median().sort_values(ascending=True).index.tolist()
    sns.boxplot(data=seed_df, x="Model", y="Accuracy", order=order, hue="Model", legend=False, palette="Set2", ax=ax)
    sns.stripplot(data=seed_df, x="Model", y="Accuracy", order=order, color="black", alpha=0.55, size=4, ax=ax)
    ax.set_title("Multi-Seed Stability Analysis (10 Random Stratified 70:30 Splits)")
    ax.set_ylabel("Test Accuracy")
    ax.set_xlabel("Model")
    plt.xticks(rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
