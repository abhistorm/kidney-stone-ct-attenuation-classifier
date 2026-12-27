"""Figures generated from the actual experiment run (matplotlib only)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import CLASS_LABELS, NUM_CLASSES
from .metrics import roc_curve_ovr


def plot_sample_patches(split, path: str, per_class: int = 3) -> str:
    fig, axes = plt.subplots(NUM_CLASSES, per_class,
                             figsize=(3.2 * per_class, 3.0 * NUM_CLASSES))
    for c in range(NUM_CLASSES):
        idx = np.nonzero(split.labels == c)[0][:per_class]
        for j, i in enumerate(idx):
            ax = axes[c][j]
            ax.imshow(split.images[i], cmap="gray", vmin=-100, vmax=1400)
            ax.contour(split.masks[i], levels=[0.5], colors="tab:orange",
                       linewidths=0.9)
            tag = " (hard)" if split.hard[i] else ""
            ax.set_title(f"{CLASS_LABELS[c]}{tag}\nmean stone HU "
                         f"{split.images[i][split.masks[i]].mean():.0f}",
                         fontsize=9)
            ax.axis("off")
    fig.suptitle("Synthetic CT-like kidney stone patches (orange = stone mask)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_confusion_and_hu(results, hu_by_class, path: str) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    cm = np.asarray(results["mlp_test"]["confusion_matrix"], dtype=float)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    ax = axes[0]
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES), [l.replace(" ", "\n") for l in CLASS_LABELS],
                  fontsize=8)
    ax.set_yticks(range(NUM_CLASSES), CLASS_LABELS, fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("MLP confusion matrix, held-out test (row-normalised)")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{int(cm[i, j])}\n{cm_norm[i, j]:.2f}",
                    ha="center", va="center", fontsize=9,
                    color="white" if cm_norm[i, j] > 0.55 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[1]
    data = [hu_by_class[c] for c in range(NUM_CLASSES)]
    parts = ax.violinplot(data, showmeans=True, showextrema=False)
    for body in parts["bodies"]:
        body.set_alpha(0.55)
    for t in results["baseline"]["thresholds_hu"]:
        ax.axhline(t, color="tab:red", linestyle="--", linewidth=1)
    ax.set_xticks(range(1, NUM_CLASSES + 1),
                  [l.replace(" ", "\n") for l in CLASS_LABELS], fontsize=8)
    ax.set_ylabel("Mean stone attenuation (HU-like)")
    ax.set_title("Why HU thresholds struggle:\nclass overlap (red = baseline cuts)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def plot_training_and_roc(history, y_test, probs_test, y_shift, probs_shift,
                          path: str) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    ax.plot(history["train_loss"], color="tab:blue")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Training loss")
    ax.set_title("MLP training loss"); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(history["val_macro_f1"], label="Val macro-F1", color="tab:green")
    ax.plot(history["val_accuracy"], label="Val accuracy", color="tab:orange")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score"); ax.set_ylim(0, 1.02)
    ax.set_title("Validation during training"); ax.legend(); ax.grid(alpha=0.3)

    ax = axes[2]
    for c in range(NUM_CLASSES):
        fpr, tpr = roc_curve_ovr(y_test, probs_test, c)
        ax.plot(fpr, tpr, label=f"{CLASS_LABELS[c]} (test)")
        fpr_s, tpr_s = roc_curve_ovr(y_shift, probs_shift, c)
        ax.plot(fpr_s, tpr_s, linestyle="--", alpha=0.65)
    ax.plot([0, 1], [0, 1], color="grey", linestyle=":")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("One-vs-rest ROC (solid test, dashed shifted)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path
