"""End-to-end experiment: generate, featurise, train, evaluate, report.

Splits are patient-disjoint. The shifted test split reuses the test patients'
patches under a scanner/dose shift (more noise, HU drift, softened contrast)
to measure robustness. All numbers written to results.json come from the
actual run; nothing is hard-coded.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .baseline import HUThresholdBaseline
from .config import CLASS_NAMES, NUM_CLASSES, ExperimentConfig
from .data import apply_shift, augment_images, generate_dataset
from .features import FEATURE_NAMES, Standardiser, extract_batch
from .metrics import macro_f1, summarise
from .model import MLP
from .visualize import (ensure_dir, plot_confusion_and_hu,
                        plot_sample_patches, plot_training_and_roc)


def _subset_accuracy(y, pred, mask):
    if mask.sum() == 0:
        return None
    return float((pred[mask] == y[mask]).mean())


def run_experiment(config: ExperimentConfig | None = None,
                   output_dir: str = ".", make_figures: bool = True,
                   verbose: bool = True) -> dict:
    cfg = config or ExperimentConfig()
    started = time.time()
    splits = generate_dataset(cfg.dataset)
    splits["test_shifted"] = apply_shift(splits["test"], cfg.shift)
    if verbose:
        for name, split in splits.items():
            print(f"{name}: {len(split)} patches, "
                  f"{len(np.unique(split.patient_ids))} patients, "
                  f"hard={int(split.hard.sum())}")

    features = {name: extract_batch(split.images)
                for name, split in splits.items()}
    # Scanner-style augmentation of the training split only (one extra copy).
    aug_features = extract_batch(augment_images(splits["train"].images))
    train_X = np.vstack([features["train"], aug_features])
    train_y = np.concatenate([splits["train"].labels, splits["train"].labels])
    standardiser = Standardiser().fit(train_X)
    scaled = {name: standardiser.transform(X) for name, X in features.items()}
    scaled_train = standardiser.transform(train_X)

    # HU-threshold baseline (raw features; it reads mean HU only).
    baseline = HUThresholdBaseline().fit(features["train"], splits["train"].labels)

    # From-scratch MLP with validation early stopping.
    model = MLP(input_dim=len(FEATURE_NAMES), num_classes=NUM_CLASSES,
                config=cfg.train)
    X_val, y_val = scaled["val"], splits["val"].labels
    model.fit(scaled_train, train_y, X_val, y_val,
              val_metric=lambda m: macro_f1(y_val, m.predict(X_val), NUM_CLASSES))
    if verbose:
        print(f"MLP: {model.count_parameters()} parameters, "
              f"best epoch {model.best_epoch + 1}, "
              f"epochs run {len(model.history['train_loss'])}")

    results = {
        "synthetic_data": True,
        "disclaimer": "Procedural synthetic patches. Not patient data, "
                      "not a medical device.",
        "seed": cfg.dataset.seed,
        "feature_count": len(FEATURE_NAMES),
        "train_rows_with_augmentation": int(train_X.shape[0]),
        "feature_names": FEATURE_NAMES,
        "mlp_parameters": model.count_parameters(),
        "mlp_best_epoch": model.best_epoch + 1,
        "mlp_epochs_run": len(model.history["train_loss"]),
        "splits": {name: {"patches": len(split),
                          "patients": int(len(np.unique(split.patient_ids))),
                          "hard_cases": int(split.hard.sum()),
                          "class_counts": {CLASS_NAMES[int(k)]: v for k, v
                                           in split.class_counts().items()}}
                   for name, split in splits.items()},
        "baseline": {
            "centroids_hu": {CLASS_NAMES[c]: float(baseline.centroids_[c] * 1000)
                             for c in range(NUM_CLASSES)},
            "thresholds_hu": [float(t) for t in baseline.thresholds_hu_],
            "threshold_order": [CLASS_NAMES[c] for c in baseline.sorted_classes_],
        },
        "history": {k: [float(v) for v in vals]
                    for k, vals in model.history.items()},
    }
    probs_cache = {}
    for split_name in ("val", "test", "test_shifted"):
        y = splits[split_name].labels
        mlp_probs = model.predict_proba(scaled[split_name])
        base_probs = baseline.predict_proba(features[split_name])
        probs_cache[split_name] = mlp_probs
        results[f"mlp_{split_name}"] = summarise(y, mlp_probs, NUM_CLASSES,
                                                 CLASS_NAMES)
        results[f"baseline_{split_name}"] = summarise(y, base_probs, NUM_CLASSES,
                                                      CLASS_NAMES)
        hard = splits[split_name].hard
        results[f"hard_case_accuracy_{split_name}"] = {
            "mlp": _subset_accuracy(y, mlp_probs.argmax(axis=1), hard),
            "baseline": _subset_accuracy(y, base_probs.argmax(axis=1), hard),
            "n_hard": int(hard.sum()),
        }
        if verbose:
            print(f"{split_name}: MLP acc "
                  f"{results[f'mlp_{split_name}']['accuracy']:.4f} macro-F1 "
                  f"{results[f'mlp_{split_name}']['macro_f1']:.4f} | baseline acc "
                  f"{results[f'baseline_{split_name}']['accuracy']:.4f} macro-F1 "
                  f"{results[f'baseline_{split_name}']['macro_f1']:.4f}")

    # Mean stone HU per class on test, for the overlap figure.
    mean_hu_idx = FEATURE_NAMES.index("hu_mean")
    hu_by_class = {c: features["test"][splits["test"].labels == c, mean_hu_idx] * 1000
                   for c in range(NUM_CLASSES)}
    results["test_mean_hu_by_class"] = {
        CLASS_NAMES[c]: {"mean": float(hu_by_class[c].mean()),
                         "std": float(hu_by_class[c].std())}
        for c in range(NUM_CLASSES)}
    results["runtime_seconds"] = round(time.time() - started, 2)

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    if make_figures:
        img_dir = ensure_dir(os.path.join(output_dir, "docs", "images"))
        plot_sample_patches(splits["test"],
                            os.path.join(img_dir, "sample_patches.png"))
        plot_confusion_and_hu(results, hu_by_class,
                              os.path.join(img_dir, "confusion_and_hu_overlap.png"))
        plot_training_and_roc(model.history, splits["test"].labels,
                              probs_cache["test"],
                              splits["test_shifted"].labels,
                              probs_cache["test_shifted"],
                              os.path.join(img_dir, "training_and_roc.png"))
    return results
