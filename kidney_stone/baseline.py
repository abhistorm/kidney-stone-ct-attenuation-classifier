"""Simple HU-threshold / rule baseline.

Clinical practice often leans first on mean stone attenuation. This baseline
formalises that: it learns one mean-HU centroid per class on the training
split and assigns each stone to the nearest centroid, which is exactly a set
of HU thresholds midway between sorted centroids. Soft probabilities come
from a Gaussian kernel around each centroid so log-loss / AUC are defined.
It uses no texture and no shape information at all.
"""
from __future__ import annotations

import numpy as np

from .config import NUM_CLASSES
from .features import FEATURE_NAMES

_MEAN_HU_IDX = FEATURE_NAMES.index("hu_mean")


class HUThresholdBaseline:
    def __init__(self):
        self.centroids_ = None      # in scaled units (HU / 1000)
        self.bandwidth_ = None
        self.thresholds_hu_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "HUThresholdBaseline":
        mean_hu = X[:, _MEAN_HU_IDX]
        self.centroids_ = np.array(
            [mean_hu[y == c].mean() for c in range(NUM_CLASSES)])
        pooled_sd = float(np.mean([mean_hu[y == c].std()
                                   for c in range(NUM_CLASSES)]))
        self.bandwidth_ = max(pooled_sd, 1e-3)
        order = np.argsort(self.centroids_)
        sorted_c = self.centroids_[order]
        self.thresholds_hu_ = ((sorted_c[:-1] + sorted_c[1:]) / 2 * 1000).tolist()
        self.sorted_classes_ = order.tolist()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.centroids_ is None:
            raise RuntimeError("Baseline is not fitted")
        mean_hu = X[:, _MEAN_HU_IDX][:, None]
        dist2 = (mean_hu - self.centroids_[None, :]) ** 2
        logits = -dist2 / (2 * self.bandwidth_ ** 2)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)
