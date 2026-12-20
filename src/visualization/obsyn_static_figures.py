"""Static figures for OBSYN."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.core.obsyn_contracts import ObsynEvaluationReport
from src.evaluation.obesity_evaluation import SCHEMES

FIGURE_FILES: tuple[str, ...] = ("obsyn_validation_schemes.png", "obsyn_class_mix.png", "obsyn_real_confusion.png")
COLORS = {"real": "#0F766E", "synthetic": "#CBD5E1", "lightgbm": "#0F766E", "logistic": "#64748B", "rose": "#BE123C"}
SHORT = {"Insufficient_Weight": "Insufficient", "Normal_Weight": "Normal", "Overweight_Level_I": "Overweight I",
         "Overweight_Level_II": "Overweight II", "Obesity_Type_I": "Obesity I", "Obesity_Type_II": "Obesity II",
         "Obesity_Type_III": "Obesity III"}


def _finish(axis, title: str) -> None:
    """Shared styling."""
    axis.set_title(title, loc="left", fontweight="bold", color="#111827", fontsize=10)
    axis.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)


def plot_validation_schemes(report: ObsynEvaluationReport, majority: float) -> plt.Figure:
    """Accuracy per scheme for both feature sets, against the majority-class rate on real rows."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor="#F8FAFC", sharey=True)
    labels = ["Random,\nall rows", "Same,\nreal rows", "Real held out,\nsynthetic in train", "Real\nrows only"]
    for axis, (feature_set, title) in zip(axes, (("all", "With height and weight"), ("habits", "Habits only"))):
        part = report.scheme_df[report.scheme_df["feature_set"] == feature_set]
        for offset, model in ((-0.2, "logistic"), (0.2, "lightgbm")):
            values = part[part["model"] == model].set_index("scheme").loc[list(SCHEMES), "accuracy"]
            bars = axis.bar(np.arange(4) + offset, values, width=0.38, color=COLORS[model], label={"logistic": "Logistic", "lightgbm": "LightGBM"}[model])
            axis.bar_label(bars, fmt="%.2f", fontsize=7.5)
        axis.axhline(majority, color=COLORS["rose"], linestyle="--", linewidth=1)
        axis.text(-0.45, majority + 0.015, f"always 'Normal': {majority:.2f}", color=COLORS["rose"], fontsize=8, ha="left")
        axis.set_xticks(range(4), labels, fontsize=8)
        _finish(axis, title)
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    return fig


def plot_class_mix(class_mix: pd.DataFrame) -> plt.Figure:
    """Real and synthetic rows per class."""
    fig, axis = plt.subplots(figsize=(9.5, 4.2), facecolor="#F8FAFC")
    names = [SHORT[c] for c in class_mix["class"]]
    axis.bar(names, class_mix["real"], color=COLORS["real"], label="Real answers")
    axis.bar(names, class_mix["synthetic"], bottom=class_mix["real"], color=COLORS["synthetic"], label="Synthetic (SMOTE)")
    for i, real in enumerate(class_mix["real"]):
        axis.text(i, real + 4, str(real), ha="center", fontsize=8, color=COLORS["real"])
    axis.legend(frameon=False, fontsize=8)
    axis.tick_params(axis="x", labelsize=8)
    _finish(axis, "Rows per class: the balanced classes are made of synthetic rows")
    fig.tight_layout()
    return fig


def plot_real_confusion(confusion: pd.DataFrame) -> plt.Figure:
    """Confusion of the habits-only LightGBM trained and tested on real rows."""
    fig, axis = plt.subplots(figsize=(7, 5.6), facecolor="#F8FAFC")
    values = confusion.to_numpy()
    axis.imshow(values, cmap="Greens")
    names = [SHORT[c] for c in confusion.index]
    axis.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=8)
    axis.set_yticks(range(len(names)), names, fontsize=8)
    for (i, j), v in np.ndenumerate(values):
        axis.text(j, i, str(v), ha="center", va="center", fontsize=8, color="white" if v > values.max() / 2 else "#111827")
    axis.set_xlabel("Predicted")
    axis.set_ylabel("True")
    axis.set_title("Habits only, real rows: most people are predicted 'Normal'", loc="left", fontweight="bold", fontsize=10)
    fig.tight_layout()
    return fig


def render_obsyn_figures(report: ObsynEvaluationReport, extras: dict, images_dir: Path) -> None:
    """Write the three figures; extras carries the class mix and the majority rate."""
    images_dir.mkdir(parents=True, exist_ok=True)
    figures = (plot_validation_schemes(report, extras["majority"]), plot_class_mix(extras["class_mix"]),
               plot_real_confusion(report.real_confusion_df))
    for fig, name in zip(figures, FIGURE_FILES):
        fig.savefig(images_dir / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
