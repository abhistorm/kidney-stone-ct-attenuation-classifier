"""Classification metrics implemented from scratch (NumPy only)."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def accuracy(y_true, y_pred) -> float:
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def per_class_prf(y_true, y_pred, num_classes: int) -> list:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    rows = []
    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) \
            if precision + recall else 0.0
        rows.append({"precision": float(precision), "recall": float(recall),
                     "f1": float(f1), "support": int(cm[c, :].sum())})
    return rows


def macro_f1(y_true, y_pred, num_classes: int) -> float:
    return float(np.mean([r["f1"] for r in per_class_prf(y_true, y_pred, num_classes)]))


def balanced_accuracy(y_true, y_pred, num_classes: int) -> float:
    return float(np.mean([r["recall"]
                          for r in per_class_prf(y_true, y_pred, num_classes)]))


def log_loss(y_true, probs) -> float:
    probs = np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)
    return float(-np.log(probs[np.arange(len(y_true)), y_true]).mean())


def _binary_auc(y_binary, scores) -> float:
    """Rank-based AUC with tie handling."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = np.asarray(scores)[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    pos = y_binary == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def roc_auc_ovr(y_true, probs, num_classes: int) -> dict:
    per_class = []
    for c in range(num_classes):
        per_class.append(_binary_auc((np.asarray(y_true) == c).astype(int),
                                     np.asarray(probs)[:, c]))
    return {"per_class": [float(a) for a in per_class],
            "macro": float(np.nanmean(per_class))}


def roc_curve_ovr(y_true, probs, class_id: int, points: int = 120):
    y_bin = (np.asarray(y_true) == class_id).astype(int)
    scores = np.asarray(probs)[:, class_id]
    thresholds = np.quantile(scores, np.linspace(0, 1, points))
    fpr, tpr = [], []
    for t in thresholds[::-1]:
        pred = scores >= t
        tp = int((pred & (y_bin == 1)).sum()); fn = int((~pred & (y_bin == 1)).sum())
        fp = int((pred & (y_bin == 0)).sum()); tn = int((~pred & (y_bin == 0)).sum())
        tpr.append(tp / max(tp + fn, 1)); fpr.append(fp / max(fp + tn, 1))
    return np.asarray(fpr), np.asarray(tpr)


def expected_calibration_error(y_true, probs, bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=float)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == np.asarray(y_true)).astype(float)
    ece, n = 0.0, len(conf)
    for lo in np.linspace(0, 1, bins, endpoint=False):
        sel = (conf > lo) & (conf <= lo + 1.0 / bins)
        if sel.any():
            ece += sel.sum() / n * abs(correct[sel].mean() - conf[sel].mean())
    return float(ece)


def summarise(y_true, probs, num_classes: int, class_names) -> dict:
    y_pred = np.argmax(probs, axis=1)
    rows = per_class_prf(y_true, y_pred, num_classes)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred, num_classes),
        "macro_f1": macro_f1(y_true, y_pred, num_classes),
        "log_loss": log_loss(y_true, probs),
        "ece": expected_calibration_error(y_true, probs),
        "roc_auc_macro": roc_auc_ovr(y_true, probs, num_classes)["macro"],
        "roc_auc_per_class": {
            class_names[c]: roc_auc_ovr(y_true, probs, num_classes)["per_class"][c]
            for c in range(num_classes)},
        "per_class": {class_names[c]: rows[c] for c in range(num_classes)},
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, num_classes).tolist(),
    }
