"""Command line interface.

Examples:
    python -m kidney_stone.cli run
    python -m kidney_stone.cli demo --class-id 2
    python -m kidney_stone.cli describe
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .config import CLASS_LABELS, CLASS_NAMES, SPECS, DatasetConfig
from .data import _make_patch
from .experiment import run_experiment
from .features import FEATURE_NAMES, extract_features


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="kidney-stone",
        description="Synthetic CT kidney stone composition classifier "
                    "(research demo, not a medical device).")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the full experiment")
    run.add_argument("--output-dir", default=".")
    run.add_argument("--no-figures", action="store_true")

    demo = sub.add_parser("demo", help="generate one patch and show features")
    demo.add_argument("--class-id", type=int, default=0,
                      choices=range(len(CLASS_NAMES)))
    demo.add_argument("--seed", type=int, default=123)

    sub.add_parser("describe", help="print class specs and feature list")
    args = parser.parse_args(argv)

    if args.command == "run":
        results = run_experiment(output_dir=args.output_dir,
                                 make_figures=not args.no_figures)
        print(json.dumps({
            "mlp_test_accuracy": results["mlp_test"]["accuracy"],
            "mlp_test_macro_f1": results["mlp_test"]["macro_f1"],
            "baseline_test_accuracy": results["baseline_test"]["accuracy"],
            "mlp_shifted_accuracy": results["mlp_test_shifted"]["accuracy"],
        }, indent=2))
        return 0

    if args.command == "demo":
        rng = np.random.default_rng(args.seed)
        patient = {"hu_offset": 0.0, "bg_offset": 0.0,
                   "noise_factor": 1.0, "size_factor": 1.0}
        image, mask, hard = _make_patch(rng, DatasetConfig(), args.class_id,
                                       patient)
        feats = extract_features(image)
        print(f"True class: {CLASS_LABELS[args.class_id]} (hard={hard})")
        print(f"Stone pixels: {int(mask.sum())}, "
              f"mean stone HU: {image[mask].mean():.1f}, "
              f"background HU: {image[~mask].mean():.1f}")
        for name, value in zip(FEATURE_NAMES, feats):
            print(f"  {name:22s} {value: .4f}")
        return 0

    for spec in SPECS:
        print(f"{spec.name:18s} mean HU {spec.mean_hu:6.0f} "
              f"+/- {spec.hu_spread:4.0f}, lobes={spec.lobes}, "
              f"spikiness={spec.spikiness}")
    print(f"\n{len(FEATURE_NAMES)} features: {', '.join(FEATURE_NAMES)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
