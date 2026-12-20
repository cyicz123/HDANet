"""CLI runner for M22 / A_10 fixed unseen total mass H(t) spatial allocation test."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Sequence

import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.data.fusion_datamodule import get_protocol_b_splits
from src.pilots.m22_fixed_mass import (
    DEFAULT_REG_GRID,
    DEFAULT_VIDEO_LIST,
    VALID_LOSS_TYPES,
    VALID_WEIGHT_MODES,
    load_gt_counts,
    load_predictions_array,
    load_video_features,
    load_wifi_spatial_features,
    parse_perturbed_wifi_paths,
    parse_reg_grid,
    run_m22_experiment,
    save_m22_artifacts,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run M22 / A_10 fixed unseen total mass H(t) spatial allocation experiment "
            "on Protocol B (contiguous_guard)."
        )
    )
    parser.add_argument(
        "--b0-preds-npz",
        type=str,
        required=True,
        help=(
            "Protocol B B0 WiFi-only predictions: single .npz with preds (2280,5) / indexed subset, "
            "single .npz with train_preds/val_preds/test_preds, or directory with train/val/test.npz."
        ),
    )
    parser.add_argument(
        "--video-preds-npz",
        type=str,
        default=None,
        help=(
            "Optional frozen visible 3-zone (S3/S4/S5) predictions. "
            "Defaults to B0's S3/S4/S5 when omitted."
        ),
    )
    parser.add_argument(
        "--video-features-path",
        type=str,
        required=True,
        help=(
            "3-camera visible foreground pixel fractions (.npy/.npz shaped (2280, 3)) "
            "or directory of foreground masks / crop_video*.pt files."
        ),
    )
    parser.add_argument(
        "--index-path",
        type=str,
        default=None,
        help=(
            "Optional path to trainidx15rand.mat used when --video-features-path is a directory "
            "containing legacy *_train.pt / *_test.pt files."
        ),
    )
    parser.add_argument(
        "--wifi-map-path",
        type=str,
        required=True,
        help=(
            "Per-second WiFi density map (.mat scipy/HDF5 v7.3, .npz, or .npy) shaped "
            "(2280, 140, 80), (2280, 1, 140, 80), (2280, 7, 4), or (2280, 28)."
        ),
    )
    parser.add_argument(
        "--gt-path",
        type=str,
        required=True,
        help="Path to gt_counts.mat (scipy or HDF5 v7.3, shape (2280, 6)).",
    )
    parser.add_argument(
        "--loss-type",
        type=str,
        choices=list(VALID_LOSS_TYPES),
        default="weighted_l1",
        help="Share fitting loss (default: weighted_l1 aligned with D).",
    )
    parser.add_argument(
        "--weight-mode",
        type=str,
        choices=list(VALID_WEIGHT_MODES),
        default="gt_mass",
        help="Sample weight definition on valid training timesteps (default: gt_mass).",
    )
    parser.add_argument(
        "--reg-grid",
        type=str,
        default=",".join(str(r) for r in DEFAULT_REG_GRID),
        help="Comma-separated L2 regularization grid selected strictly on Protocol B val.",
    )
    parser.add_argument(
        "--perturbed-wifi-paths",
        action="append",
        default=[],
        help=(
            "Optional repeatable or comma-separated name=path perturbed WiFi sources "
            "(e.g. asle2=/path/to/R1_wifilocounts_asle2.mat,raps=/path/to/R1_desmaps_raps.mat)."
        ),
    )
    parser.add_argument(
        "--run-spatial-perm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run deterministic test-set 28-cell spatial permutation control (default: enabled).",
    )
    parser.add_argument(
        "--n-spatial-perms",
        type=int,
        default=5,
        help="Number of deterministic spatial permutations when --run-spatial-perm is enabled.",
    )
    parser.add_argument(
        "--video-list",
        type=int,
        nargs="+",
        default=list(DEFAULT_VIDEO_LIST),
        help="Camera ordering (default: 3 5 4 2 1).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic seed (default: 0).")
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for m22_results.json and m22_preds.npz.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    reg_grid = parse_reg_grid(args.reg_grid)
    pert_specs = parse_perturbed_wifi_paths(args.perturbed_wifi_paths)

    gt_counts = load_gt_counts(args.gt_path)
    b0_preds = load_predictions_array(
        args.b0_preds_npz, tr_idx, va_idx, te_idx, required_cols=(0, 1, 2, 3, 4)
    )

    video_preds = None
    video_preds_source = "b0_preds_fallback"
    if args.video_preds_npz:
        video_preds = load_predictions_array(
            args.video_preds_npz,
            tr_idx,
            va_idx,
            te_idx,
            required_cols=(2, 3, 4),
            required_splits=("val", "test"),
        )
        video_preds_source = str(args.video_preds_npz)

    video_features = load_video_features(
        args.video_features_path,
        video_list=args.video_list,
        n_seen_cameras=3,
        index_path=args.index_path,
    )
    _, wifi_norm = load_wifi_spatial_features(args.wifi_map_path)

    perturbed_wifi_norm: Dict[str, Any] = {}
    perturbed_paths_meta: Dict[str, str] = {}
    for name, path in pert_specs:
        _, p_norm = load_wifi_spatial_features(path)
        perturbed_wifi_norm[name] = p_norm
        perturbed_paths_meta[name] = str(path)

    input_metadata: Dict[str, Any] = {
        "b0_preds_npz": str(args.b0_preds_npz),
        "video_preds_npz": str(args.video_preds_npz) if args.video_preds_npz else None,
        "video_features_path": str(args.video_features_path),
        "index_path": str(args.index_path) if args.index_path else None,
        "wifi_map_path": str(args.wifi_map_path),
        "gt_path": str(args.gt_path),
        "perturbed_wifi_paths": perturbed_paths_meta,
    }

    results, npz_payload, _ = run_m22_experiment(
        b0_preds=b0_preds,
        gt_counts=gt_counts,
        video_features=video_features,
        wifi_norm_features=wifi_norm,
        video_preds=video_preds,
        video_preds_source=video_preds_source,
        loss_type=args.loss_type,
        weight_mode=args.weight_mode,
        reg_grid=reg_grid,
        seed=args.seed,
        perturbed_wifi_norm=perturbed_wifi_norm,
        run_spatial_perm=bool(args.run_spatial_perm),
        n_spatial_perms=int(args.n_spatial_perms),
        video_list=args.video_list,
        input_metadata=input_metadata,
    )
    json_path, npz_path = save_m22_artifacts(args.output_dir, results, npz_payload)

    summary = {
        "json_path": str(json_path),
        "npz_path": str(npz_path),
        "split_protocol": results["split_protocol"],
        "loss_type": results["loss_type"],
        "selected_reg": results["selected_reg"],
        "test_D": {
            name: results["controls"][name]["test"]["D"]
            for name in results["controls"]
        },
        "test_U_var": results["conservation"]["test_u_variance"],
        "test_total_mae_var": results["conservation"]["test_total_mae_variance"],
        "test_max_conservation_err": results["conservation"]["test_max_conservation_err"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
