"""Visualization helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import RocCurveDisplay


def save_eda_plots(df: pd.DataFrame, target_col: str, output_dir: Path) -> None:
    """Save feature distributions and correlation heatmap."""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    numeric_cols = [c for c in df.columns if c != target_col and pd.api.types.is_numeric_dtype(df[c])]
    dist_cols = numeric_cols[:6]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
    for i, col in enumerate(dist_cols):
        sns.histplot(df[col].dropna(), kde=True, ax=axes[i], color="#2563eb")
        axes[i].set_title(f"Distribution: {col}")
    for j in range(len(dist_cols), 6):
        axes[j].axis("off")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_distributions.png", dpi=180)
    plt.close(fig)

    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=180)
    plt.close(fig)


def save_roc_plot(y_test, baseline_scores, anfis_scores, output_path: Path) -> None:
    """Save ROC curve comparison plot."""
    fig, ax = plt.subplots(figsize=(8, 6))
    RocCurveDisplay.from_predictions(y_test, baseline_scores, ax=ax, name="Baseline Logistic Regression")
    RocCurveDisplay.from_predictions(y_test, anfis_scores, ax=ax, name="Neuro-Fuzzy (ANFIS-like)")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
    ax.set_title("ROC Curve Comparison")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_loss_curve(loss_history: list[float], output_path: Path) -> None:
    """Save ANFIS training loss curve."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(loss_history, color="#dc2626")
    ax.set_title("ANFIS Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
