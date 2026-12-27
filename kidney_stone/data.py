"""Procedural synthetic CT-like kidney stone patches.

Each patch is a 48x48 float array in Hounsfield-unit-like values: a stone
region with class-specific attenuation, texture and shape embedded in a
soft-tissue background. Patients carry their own attenuation offset, noise
level and size tendency, and splits are patient-disjoint, so a model cannot
memorise a patient in training and be rewarded for it at test time.

A fraction of stones are deliberately hard: their core attenuation is pulled
toward another class (mixed composition) so that a single HU threshold
cannot separate the classes cleanly.

This is synthetic data for methods development. It is not patient data and
the resulting classifier is not a medical device.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import NUM_CLASSES, SPECS, DatasetConfig, ShiftConfig


@dataclass
class Split:
    images: np.ndarray        # (N, H, W) float32, HU-like values
    labels: np.ndarray        # (N,) int64
    patient_ids: np.ndarray   # (N,) int64, unique across splits
    masks: np.ndarray         # (N, H, W) bool, ground-truth stone mask
    hard: np.ndarray          # (N,) bool, mixed/overlapping cases
    name: str

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def class_counts(self) -> dict:
        return {int(c): int((self.labels == c).sum()) for c in range(NUM_CLASSES)}


def _smooth_noise(rng: np.random.Generator, size: int, scale: float) -> np.ndarray:
    """Low-frequency random field via repeated box blur of white noise."""
    field = rng.standard_normal((size, size))
    passes = max(1, int(round(scale)))
    for _ in range(passes):
        field = (
            field
            + np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0)
            + np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1)
        ) / 5.0
    std = field.std()
    return field / std if std > 0 else field


def _stone_mask(rng, size, spec, radius, centre):
    """Class-shaped stone mask: spiky, oval, branched or round."""
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = centre
    angle = rng.uniform(0, 2 * np.pi)
    # Elliptical coordinates in a rotated frame.
    dx, dy = xx - cx, yy - cy
    ca, sa = np.cos(angle), np.sin(angle)
    u = ca * dx + sa * dy
    v = -sa * dx + ca * dy
    axis_a = radius * (1.0 + spec.ellipticity * rng.uniform(0.4, 1.0))
    axis_b = radius * (1.0 - 0.55 * spec.ellipticity * rng.uniform(0.4, 1.0))
    r_norm = np.sqrt((u / axis_a) ** 2 + (v / axis_b) ** 2)
    theta = np.arctan2(v, u)
    # Boundary roughness: sum of a few angular harmonics.
    rough = np.zeros_like(r_norm)
    for k in (3, 5, 8, 13):
        rough += rng.normal(0, 1) * np.cos(k * theta + rng.uniform(0, 2 * np.pi)) / k
    rough /= max(1e-6, np.abs(rough).max())
    boundary = 1.0 + spec.spikiness * rough
    mask = r_norm <= boundary
    # Struvite-style branching lobes.
    for _ in range(max(0, spec.lobes - 1)):
        la = rng.uniform(0, 2 * np.pi)
        dist = radius * rng.uniform(0.75, 1.25)
        ly, lx = cy + dist * np.sin(la), cx + dist * np.cos(la)
        lr = radius * spec.lobe_strength * rng.uniform(0.7, 1.15)
        mask |= (xx - lx) ** 2 + (yy - ly) ** 2 <= lr ** 2
    # Keep a margin from the patch edge.
    mask[:2, :] = mask[-2:, :] = False
    mask[:, :2] = mask[:, -2:] = False
    return mask, r_norm


def _jittered_spec(rng, spec, other=None, blend=0.0):
    """Per-stone parameter jitter, optionally blended toward another class.

    Without this, texture/shape parameters would be near-deterministic class
    fingerprints and the task would be trivially separable. Real stones vary
    a lot within a composition, and mixed stones sit between classes in
    every property, not just mean attenuation.
    """
    from dataclasses import replace

    def mix(value, other_value):
        if other is None:
            return value
        return (1 - blend) * value + blend * other_value

    def jitter(value, sigma=0.38):
        return float(value * np.exp(rng.normal(0, sigma)))

    return replace(
        spec,
        heterogeneity=jitter(mix(spec.heterogeneity, other.heterogeneity if other else 0)),
        grain=jitter(mix(spec.grain, other.grain if other else 0)),
        grain_scale=float(np.clip(
            mix(spec.grain_scale, other.grain_scale if other else 0)
            * np.exp(rng.normal(0, 0.3)), 0.7, 4.5)),
        lamination=jitter(mix(spec.lamination, other.lamination if other else 0)),
        ellipticity=float(np.clip(
            mix(spec.ellipticity, other.ellipticity if other else 0)
            + rng.normal(0, 0.13), 0.0, 0.75)),
        spikiness=float(np.clip(
            mix(spec.spikiness, other.spikiness if other else 0)
            + rng.normal(0, 0.11), 0.0, 0.6)),
        lobe_strength=float(np.clip(
            spec.lobe_strength * np.exp(rng.normal(0, 0.35)), 0.15, 0.95)),
    )


def _make_patch(rng, cfg: DatasetConfig, class_id: int, patient: dict):
    base_spec = SPECS[class_id]
    size = cfg.patch_size
    hard = bool(rng.random() < cfg.hard_fraction)
    core_hu = rng.normal(base_spec.mean_hu, base_spec.hu_spread) \
        + patient["hu_offset"]
    if hard:
        # Mixed composition: pull core HU and texture/shape toward another class.
        other_id = int(rng.choice(
            [c for c in range(NUM_CLASSES) if c != class_id]))
        pull = rng.uniform(0.35, 0.65)
        core_hu = (1 - pull) * core_hu + pull * rng.normal(
            SPECS[other_id].mean_hu, SPECS[other_id].hu_spread)
        spec = _jittered_spec(rng, base_spec, SPECS[other_id], blend=pull * 0.75)
    else:
        spec = _jittered_spec(rng, base_spec)
    radius = float(np.clip(rng.normal(spec.radius_mean, spec.radius_sd)
                           * patient["size_factor"], 4.5, 16.0))
    centre = (size / 2 + rng.normal(0, 3.0), size / 2 + rng.normal(0, 3.0))
    mask, r_norm = _stone_mask(rng, size, spec, radius, centre)

    # Background: soft tissue with low-frequency variation and a few
    # vessel-like bright specks.
    image = cfg.background_hu + patient["bg_offset"] \
        + 9.0 * _smooth_noise(rng, size, 5)
    for _ in range(rng.integers(0, 4)):
        vy, vx = rng.integers(3, size - 3, size=2)
        image[vy - 1:vy + 2, vx - 1:vx + 2] += rng.uniform(60, 130)

    # Stone interior: core + heterogeneity + lamination rings + fine grain.
    interior = np.full((size, size), core_hu)
    interior += spec.heterogeneity * _smooth_noise(rng, size, 3)
    interior += spec.lamination * np.sin(2 * np.pi * r_norm * rng.uniform(2.2, 3.4)
                                         + rng.uniform(0, 2 * np.pi))
    interior += spec.grain * _smooth_noise(rng, size, spec.grain_scale)
    # Slightly denser rim, common in procedural stone renderings.
    rim = mask & (r_norm > 0.82)
    interior[rim] += rng.uniform(20, 70)
    image[mask] = interior[mask]

    image += rng.normal(0, cfg.base_noise * patient["noise_factor"], (size, size))
    return image.astype(np.float32), mask, hard


def _make_split(rng, cfg, patients_per_class, name, patient_offset):
    images, labels, pids, masks, hard = [], [], [], [], []
    pid = patient_offset
    for class_id in range(NUM_CLASSES):
        for _ in range(patients_per_class):
            patient = {
                "hu_offset": rng.normal(0, 45),
                "bg_offset": rng.normal(0, 8),
                "noise_factor": float(np.clip(rng.normal(1.0, 0.25), 0.55, 1.7)),
                "size_factor": float(np.clip(rng.normal(1.0, 0.16), 0.7, 1.35)),
            }
            for _ in range(cfg.patches_per_patient):
                img, mask, is_hard = _make_patch(rng, cfg, class_id, patient)
                images.append(img); labels.append(class_id)
                pids.append(pid); masks.append(mask); hard.append(is_hard)
            pid += 1
    order = rng.permutation(len(labels))
    return Split(
        images=np.stack(images)[order],
        labels=np.asarray(labels, dtype=np.int64)[order],
        patient_ids=np.asarray(pids, dtype=np.int64)[order],
        masks=np.stack(masks)[order],
        hard=np.asarray(hard, dtype=bool)[order],
        name=name,
    ), pid


def generate_dataset(cfg: DatasetConfig | None = None) -> dict:
    """Return {'train','val','test'} patient-disjoint synthetic splits."""
    cfg = cfg or DatasetConfig()
    rng = np.random.default_rng(cfg.seed)
    splits, offset = {}, 0
    for name, n in (("train", cfg.train_patients_per_class),
                    ("val", cfg.val_patients_per_class),
                    ("test", cfg.test_patients_per_class)):
        splits[name], offset = _make_split(rng, cfg, n, name, offset)
    return splits


def apply_shift(split: Split, shift: ShiftConfig, seed: int = 99) -> Split:
    """Scanner/dose shift: more noise, HU drift, softened contrast, blur."""
    rng = np.random.default_rng(seed)
    images = split.images.astype(np.float64)
    centre = 200.0
    images = centre + (images - centre) * shift.contrast_scale + shift.hu_offset
    for _ in range(shift.blur_passes):
        images = (images + np.roll(images, 1, 1) + np.roll(images, -1, 1)
                  + np.roll(images, 1, 2) + np.roll(images, -1, 2)) / 5.0
    extra = 16.0 * np.sqrt(max(0.0, shift.noise_multiplier ** 2 - 1.0))
    images = images + rng.normal(0, extra, images.shape)
    return Split(images=images.astype(np.float32), labels=split.labels.copy(),
                 patient_ids=split.patient_ids.copy(), masks=split.masks.copy(),
                 hard=split.hard.copy(), name=split.name + "_shifted")


def augment_images(images: np.ndarray, seed: int = 4242) -> np.ndarray:
    """Scanner-style augmentation: per-patch HU drift, contrast and noise.

    Applied to training patches only, so the MLP cannot rely on one exact
    calibration. Ranges bracket (but do not copy) the shifted-test settings.
    """
    rng = np.random.default_rng(seed)
    out = images.astype(np.float64)
    n = out.shape[0]
    offsets = rng.uniform(-55, 55, (n, 1, 1))
    contrasts = rng.uniform(0.88, 1.06, (n, 1, 1))
    out = 200.0 + (out - 200.0) * contrasts + offsets
    noise_sd = rng.uniform(0, 26, (n, 1, 1))
    out = out + rng.standard_normal(out.shape) * noise_sd
    return out.astype(np.float32)
