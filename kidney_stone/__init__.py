"""Kidney stone CT attenuation classifier (synthetic-data research demo).

Classifies procedural CT-like stone patches into calcium oxalate, uric acid,
struvite and cystine using hand-crafted attenuation/texture/shape features
and a from-scratch NumPy MLP, benchmarked against an HU-threshold baseline.

Not a medical device. No patient data is used anywhere in this package.
"""
from .baseline import HUThresholdBaseline
from .config import CLASS_LABELS, CLASS_NAMES, ExperimentConfig
from .data import apply_shift, generate_dataset
from .experiment import run_experiment
from .features import FEATURE_NAMES, Standardiser, extract_batch, extract_features
from .model import MLP

__version__ = "1.0.0"
__all__ = [
    "CLASS_LABELS", "CLASS_NAMES", "ExperimentConfig", "FEATURE_NAMES",
    "HUThresholdBaseline", "MLP", "Standardiser", "apply_shift",
    "extract_batch", "extract_features", "generate_dataset", "run_experiment",
]
