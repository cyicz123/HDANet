"""CLI runner for M14 / A_2 shared sliding-window Gaussian noise placebo (pure CPU)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pilots.m14_noise_placebo import (
    DEFAULT_ALPHA_NOISE,
    DEFAULT_K_NEIGHBORS,
    DEFAULT_N_SEEDS,
    DEFAULT_NOISE_DIM,
    DEFAULT_SEED_OFFSET,
    run_m14_suite,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run M14/A_2 shared sliding-window Gaussian noise placebo across "
            "Protocol A (K=60), Protocol B (K=60), and Protocol A (K=1)."
        )
    )
    parser.add_argument(
        "--gt-path",
        type=str,
        required=True,
        help="Path to gt_counts.mat (scipy v5 or HDF5 v7.3, shape (2280, 6)).",
    )
    parser.add_argument(
        "--split-mat-path",
        type=str,
        required=True,
        help="Path to trainidx15rand.mat for Protocol A (legacy_swap).",
    )
    parser.add_argument(
        "--vis-features-path",
        type=str,
        required=True,
        help=(
            "Path to pre-extracted visual features (.npz/.npy shaped (2280, 3) or (2280, 6)) "
            "OR directory containing 5-foregroundmask/ or crop_video*.pt."
        ),
    )
    parser.add_argument(
        "--real-wifi-path",
        type=str,
        default=None,
        help=(
            "Optional path to real sw60 WiFi density maps (.mat (2280, 140, 80) "
            "block-summed 20x20 to 28-D, or pre-downsampled (2280, 28) .npz/.npy)."
        ),
    )
    parser.add_argument(
        "--noise-dim",
        type=int,
        default=DEFAULT_NOISE_DIM,
        help=f"Gaussian noise dimensionality (default: {DEFAULT_NOISE_DIM}).",
    )
    parser.add_argument(
        "--alpha-noise",
        type=float,
        default=DEFAULT_ALPHA_NOISE,
        help=f"Scaling factor applied to standardized noise/WiFi features (default: {DEFAULT_ALPHA_NOISE}).",
    )
    parser.add_argument(
        "--k-neighbors",
        type=int,
        default=DEFAULT_K_NEIGHBORS,
        help=f"Number of neighbors for uniform Euclidean k-NN regressor (default: {DEFAULT_K_NEIGHBORS}).",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=DEFAULT_N_SEEDS,
        help=f"Number of paired seeds (default: {DEFAULT_N_SEEDS}).",
    )
    parser.add_argument(
        "--seed-offset",
        type=int,
        default=DEFAULT_SEED_OFFSET,
        help=f"Starting seed index; runs seed_offset..seed_offset+n_seeds-1 (default: {DEFAULT_SEED_OFFSET}).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory where m14_results.json and .npz artifacts will be written.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    result = run_m14_suite(
        gt_path=args.gt_path,
        split_mat_path=args.split_mat_path,
        vis_features_path=args.vis_features_path,
        output_dir=args.output_dir,
        real_wifi_path=args.real_wifi_path,
        noise_dim=args.noise_dim,
        alpha_noise=args.alpha_noise,
        k_neighbors=args.k_neighbors,
        n_seeds=args.n_seeds,
        seed_offset=args.seed_offset,
        repo_root=PROJECT_ROOT,
    )

    summary = {
        "verdict": result["verdict"]["level"],
        "git_commit": result["git_commit"],
        "split_protocol": result["split_protocol"],
        "evaluation_type": result["evaluation_type"],
        "vis_feature_mode": result["config"]["vis_feature_mode"],
        "experiments": {
            name: {
                "split_protocol": exp["split_protocol"],
                "window_k": exp["window_k"],
                "s12_median_gain": exp["results"]["s12"]["median_gain"],
                "s12_wilcoxon_greater_p": exp["results"]["s12"]["wilcoxon_greater"]["pvalue"],
                "total_median_gain": exp["results"]["total"]["median_gain"],
                "total_wilcoxon_greater_p": exp["results"]["total"]["wilcoxon_greater"]["pvalue"],
                "frac_contains_train_timestep": exp["shared_seconds_stats"][
                    "frac_contains_train_timestep"
                ],
                "frac_shared_raw_seconds_pos": exp["shared_seconds_stats"][
                    "frac_shared_raw_seconds_pos"
                ],
            }
            for name, exp in result["experiments"].items()
        },
        "artifacts": result["artifacts"],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
