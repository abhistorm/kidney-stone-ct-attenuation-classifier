"""Configuration and class definitions for the synthetic CT stone study.

All attenuation values are *procedural* Hounsfield-unit-like numbers chosen
to mimic the qualitative ordering reported in the literature (uric acid
stones attenuate least, calcium oxalate most, struvite and cystine in
between and overlapping). They are not measurements from real patients.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CLASS_NAMES = ("calcium_oxalate", "uric_acid", "struvite", "cystine")
CLASS_LABELS = ("Calcium oxalate", "Uric acid", "Struvite", "Cystine")
NUM_CLASSES = len(CLASS_NAMES)


@dataclass(frozen=True)
class StoneSpec:
    """Generative parameters for one stone composition class."""

    name: str
    mean_hu: float          # central attenuation of the stone core
    hu_spread: float        # between-stone SD of the core mean
    heterogeneity: float    # within-stone low-frequency variation (HU)
    grain: float            # fine texture amplitude (HU)
    grain_scale: float      # fine texture spatial scale (pixels, larger=smoother)
    lamination: float       # concentric ring amplitude (HU)
    radius_mean: float      # mean stone radius in pixels
    radius_sd: float
    ellipticity: float      # typical axis ratio deviation from a circle
    spikiness: float        # boundary roughness amplitude
    lobes: int              # number of lobes (struvite branches)
    lobe_strength: float


SPECS = (
    # Dense, spiky, strongly laminated.
    StoneSpec("calcium_oxalate", 1080.0, 150.0, 130.0, 55.0, 1.6, 95.0,
              9.5, 2.2, 0.28, 0.30, 1, 0.0),
    # Low attenuation, smooth oval, homogeneous.
    StoneSpec("uric_acid", 390.0, 75.0, 45.0, 22.0, 2.6, 18.0,
              10.5, 2.6, 0.42, 0.06, 1, 0.0),
    # Mid attenuation, branched / multi-lobed, heterogeneous.
    StoneSpec("struvite", 760.0, 110.0, 105.0, 48.0, 2.0, 40.0,
              11.5, 2.8, 0.35, 0.18, 4, 0.55),
    # Mid attenuation overlapping struvite, round, fine ground-glass grain.
    StoneSpec("cystine", 665.0, 95.0, 60.0, 70.0, 1.1, 30.0,
              9.0, 2.0, 0.14, 0.08, 1, 0.0),
)


@dataclass(frozen=True)
class DatasetConfig:
    patch_size: int = 48
    seed: int = 20261227
    # Patients per class per split. Each patient contributes several patches
    # and appears in exactly one split (patient-disjoint evaluation).
    train_patients_per_class: int = 110
    val_patients_per_class: int = 30
    test_patients_per_class: int = 45
    patches_per_patient: int = 4
    hard_fraction: float = 0.20      # overlapping / mixed-composition cases
    background_hu: float = 42.0      # kidney parenchyma-like background
    base_noise: float = 16.0         # image noise SD (HU)


@dataclass(frozen=True)
class ShiftConfig:
    """Scanner / dose shift applied to the shifted test split only."""

    noise_multiplier: float = 2.0    # lower dose -> noisier
    hu_offset: float = 45.0          # calibration drift
    contrast_scale: float = 0.93     # reconstruction kernel softening
    blur_passes: int = 1             # extra smoothing


@dataclass(frozen=True)
class TrainConfig:
    hidden_dims: tuple = (96, 48)
    epochs: int = 90
    batch_size: int = 64
    learning_rate: float = 2.5e-3
    weight_decay: float = 1.5e-4
    dropout: float = 0.15
    label_smoothing: float = 0.03
    patience: int = 18
    seed: int = 7


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    shift: ShiftConfig = field(default_factory=ShiftConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
