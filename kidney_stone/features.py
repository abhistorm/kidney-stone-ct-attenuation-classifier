"""Hand-crafted attenuation, texture and shape features.

The stone is segmented by a simple HU threshold (stones attenuate far more
than soft tissue), then described by:
  * HU statistics and a coarse HU histogram inside the mask,
  * grey-level co-occurrence (GLCM) texture summaries,
  * a local binary pattern (LBP) histogram,
  * shape descriptors from mask moments (area, compactness, eccentricity,
    extent, solidity proxy, radial spread),
  * a radial attenuation profile (core to rim) that captures lamination,
  * gradient / Laplacian energy inside the stone.
Everything is NumPy-only and deterministic.
"""
from __future__ import annotations

import numpy as np

SEGMENT_THRESHOLD_HU = 170.0
HU_BINS = np.array([170, 320, 470, 620, 770, 920, 1070, 1250, 1600], dtype=float)

FEATURE_NAMES = (
    ["mask_area_frac", "perimeter_ratio", "compactness", "eccentricity",
     "extent", "solidity_proxy", "radial_cv", "centroid_offset"]
    + ["hu_mean", "hu_std", "hu_min", "hu_max", "hu_p10", "hu_p25", "hu_p50",
       "hu_p75", "hu_p90", "hu_iqr", "hu_skew", "hu_kurtosis",
       "bg_mean", "contrast_hu"]
    + [f"hu_hist_{i}" for i in range(len(HU_BINS) - 1)]
    + ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation"]
    + [f"lbp_{i}" for i in range(10)]
    + [f"radial_{i}" for i in range(6)]
    + ["grad_mean", "grad_std", "laplacian_std", "rim_minus_core"]
)


def segment(image: np.ndarray, threshold: float = SEGMENT_THRESHOLD_HU) -> np.ndarray:
    """Threshold segmentation with tiny-speck cleanup (largest component)."""
    mask = image > threshold
    if not mask.any():
        # Fall back to the brightest region so features stay defined.
        mask = image >= np.percentile(image, 97)
        return mask
    # Keep the largest 4-connected component via flood fill on a coarse grid.
    labels = np.zeros(mask.shape, dtype=np.int32)
    current, sizes = 0, {}
    h, w = mask.shape
    for sy, sx in np.argwhere(mask):
        if labels[sy, sx] != 0:
            continue
        current += 1
        stack, size = [(int(sy), int(sx))], 0
        labels[sy, sx] = current
        while stack:
            y, x = stack.pop()
            size += 1
            for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] \
                        and labels[ny, nx] == 0:
                    labels[ny, nx] = current
                    stack.append((ny, nx))
        sizes[current] = size
    largest = max(sizes, key=sizes.get)
    return labels == largest


def _glcm_features(quantised: np.ndarray, mask: np.ndarray, levels: int = 16):
    """GLCM summaries averaged over right and down offsets."""
    feats = []
    for dy, dx in ((0, 1), (1, 0)):
        a = quantised[max(0, dy):quantised.shape[0] + min(0, dy) or None,
                      max(0, dx):quantised.shape[1] + min(0, dx) or None]
        b = quantised[max(0, -dy):quantised.shape[0] + min(0, -dy) or None,
                      max(0, -dx):quantised.shape[1] + min(0, -dx) or None]
        m = mask[max(0, dy):mask.shape[0] + min(0, dy) or None,
                 max(0, dx):mask.shape[1] + min(0, dx) or None] & \
            mask[max(0, -dy):mask.shape[0] + min(0, -dy) or None,
                 max(0, -dx):mask.shape[1] + min(0, -dx) or None]
        if m.sum() < 8:
            feats.append((0.0, 1.0, 1.0, 0.0))
            continue
        glcm = np.zeros((levels, levels))
        np.add.at(glcm, (a[m], b[m]), 1.0)
        glcm = glcm + glcm.T
        glcm /= glcm.sum()
        i, j = np.mgrid[0:levels, 0:levels]
        contrast = float(((i - j) ** 2 * glcm).sum())
        homogeneity = float((glcm / (1.0 + np.abs(i - j))).sum())
        energy = float(np.sqrt((glcm ** 2).sum()))
        mu_i = float((i * glcm).sum()); mu_j = float((j * glcm).sum())
        sd_i = float(np.sqrt(((i - mu_i) ** 2 * glcm).sum())) or 1e-9
        sd_j = float(np.sqrt(((j - mu_j) ** 2 * glcm).sum())) or 1e-9
        corr = float(((i - mu_i) * (j - mu_j) * glcm).sum() / (sd_i * sd_j))
        feats.append((contrast, homogeneity, energy, corr))
    return np.mean(feats, axis=0)


def _lbp_histogram(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """10-bin uniform-LBP histogram inside the mask."""
    centre = image[1:-1, 1:-1]
    codes = np.zeros(centre.shape, dtype=np.int32)
    neighbours = [image[:-2, :-2], image[:-2, 1:-1], image[:-2, 2:],
                  image[1:-1, 2:], image[2:, 2:], image[2:, 1:-1],
                  image[2:, :-2], image[1:-1, :-2]]
    bits = [(n >= centre).astype(np.int32) for n in neighbours]
    for k, bit in enumerate(bits):
        codes += bit << k
    transitions = sum(np.abs(bits[k] - bits[(k + 1) % 8]) for k in range(8))
    popcount = sum(bits)
    uniform = np.where(transitions <= 2, popcount, 9)  # 0..8 uniform, 9 other
    inner_mask = mask[1:-1, 1:-1]
    if inner_mask.sum() == 0:
        return np.zeros(10)
    hist = np.bincount(uniform[inner_mask], minlength=10).astype(float)
    return hist / hist.sum()


def extract_features(image: np.ndarray) -> np.ndarray:
    """Return the fixed-length feature vector for one patch."""
    image = np.asarray(image, dtype=np.float64)
    mask = segment(image)
    h, w = image.shape
    area = float(mask.sum())
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    # Shape.
    eroded = mask.copy()
    eroded[1:, :] &= mask[:-1, :]; eroded[:-1, :] &= mask[1:, :]
    eroded[:, 1:] &= mask[:, :-1]; eroded[:, :-1] &= mask[:, 1:]
    perimeter = float((mask & ~eroded).sum()) or 1.0
    compactness = float(4 * np.pi * area / perimeter ** 2)
    y_c, x_c = ys - cy, xs - cx
    cov = np.cov(np.stack([y_c, x_c])) if area > 2 else np.eye(2)
    eig = np.sort(np.linalg.eigvalsh(cov))[::-1]
    eccentricity = float(np.sqrt(max(0.0, 1.0 - eig[1] / max(eig[0], 1e-9))))
    bbox_area = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    extent = area / max(bbox_area, 1.0)
    radii = np.sqrt(y_c ** 2 + x_c ** 2)
    radial_cv = float(radii.std() / max(radii.mean(), 1e-9))
    centroid_offset = float(np.hypot(cy - h / 2, cx - w / 2) / h)
    shape = [area / (h * w), perimeter / max(np.sqrt(area), 1.0), compactness,
             eccentricity, extent, extent * compactness, radial_cv,
             centroid_offset]

    # HU statistics.
    vals = image[mask]
    bg = image[~mask]
    mean, std = float(vals.mean()), float(vals.std()) or 1e-9
    pct = np.percentile(vals, [10, 25, 50, 75, 90])
    skew = float((((vals - mean) / std) ** 3).mean())
    kurt = float((((vals - mean) / std) ** 4).mean() - 3.0)
    hu_stats = [mean / 1000.0, std / 1000.0, vals.min() / 1000.0,
                vals.max() / 1000.0, *[p / 1000.0 for p in pct],
                (pct[3] - pct[1]) / 1000.0, skew, kurt,
                float(bg.mean()) / 1000.0 if bg.size else 0.0,
                (mean - float(bg.mean())) / 1000.0 if bg.size else mean / 1000.0]
    hist, _ = np.histogram(vals, bins=HU_BINS)
    hist = hist.astype(float) / max(hist.sum(), 1)

    # Texture.
    quantised = np.clip(((image - 150) / 90).astype(np.int32), 0, 15)
    glcm = _glcm_features(quantised, mask)
    lbp = _lbp_histogram(image, mask)

    # Radial attenuation profile (core -> rim), normalised by mean HU.
    r_norm = radii / max(radii.max(), 1e-9)
    radial = []
    for lo in np.linspace(0, 1, 7)[:-1]:
        sel = (r_norm >= lo) & (r_norm < lo + 1 / 6)
        radial.append(float(vals[sel].mean()) / 1000.0 if sel.any() else mean / 1000.0)
    rim_minus_core = radial[-1] - radial[0]

    gy, gx = np.gradient(image)
    grad = np.hypot(gy, gx)[mask]
    lap = (np.roll(image, 1, 0) + np.roll(image, -1, 0)
           + np.roll(image, 1, 1) + np.roll(image, -1, 1) - 4 * image)[mask]
    extra = [float(grad.mean()) / 100.0, float(grad.std()) / 100.0,
             float(lap.std()) / 100.0, rim_minus_core]

    return np.asarray(shape + hu_stats + list(hist) + list(glcm)
                      + list(lbp) + radial + extra, dtype=np.float64)


def extract_batch(images: np.ndarray) -> np.ndarray:
    return np.stack([extract_features(img) for img in images])


class Standardiser:
    """Train-set mean/std normalisation (fitted on train only)."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray) -> "Standardiser":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("Standardiser is not fitted")
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
