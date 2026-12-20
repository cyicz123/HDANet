"""CLI entrypoint for M19 / A_7 1s WiFi spatial-change triggered upload replay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import rootutils

ROOT = rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.pilots.m19_wifi_trigger import run_m19_replay


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "M19/A_7 offline replay: 1s WiFi spatial-change triggered fixed-quota "
            "synchronized 3-camera upload under Protocol B (contiguous_guard)."
        )
    )
    parser.add_argument(
        "--bs1-path",
        type=str,
        required=True,
        help="Path to 1-second WiFi density map MAT/HDF5 file (e.g. des_maps_wifi_fz15_sigma2_bs1.mat).",
    )
    parser.add_argument(
        "--video-preds-npz",
        type=str,
        required=True,
        help=(
            "Path to Protocol B unimodal V3/V4/V5 predictions (.npz file or directory "
            "containing val/test or per-camera .npz files)."
        ),
    )
    parser.add_argument(
        "--b0-preds-npz",
        type=str,
        required=True,
        help=(
            "Path to Protocol B B0 WiFi-only predictions (.npz file or directory "
            "containing val/test .npz files) providing frozen S1/S2."
        ),
    )
    parser.add_argument(
        "--gt-path",
        type=str,
        required=True,
        help="Path to gt_counts.mat (scipy MAT or HDF5/v7.3).",
    )
    parser.add_argument(
        "--block-len",
        type=int,
        default=60,
        help="Complete evaluation block length in seconds (default: 60).",
    )
    parser.add_argument(
        "--quota",
        type=int,
        default=6,
        help="Exact synchronized upload quota per block, including mandatory t_0 (default: 6).",
    )
    parser.add_argument(
        "--offsets",
        type=str,
        default="0,20,40",
        help="Comma-separated block start offsets within each contiguous segment (default: '0,20,40').",
    )
    parser.add_argument(
        "--random-seeds",
        type=int,
        default=30,
        help="Number of deterministic seeds for the random baseline (default: 30).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed for reproducible random baseline schedules (default: 0).",
    )
    parser.add_argument(
        "--smooth-k",
        type=int,
        default=1,
        help="Strictly causal within-segment trailing mean window in seconds (default: 1).",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=0,
        help="Minimum seconds between non-forced uploads (default: 0).",
    )
    parser.add_argument(
        "--video-zone-order",
        type=str,
        default=None,
        help=(
            "Optional comma-separated column order for --video-preds-npz "
            "(e.g. '3,4,5', '3,5,4', or '3,5,4,2,1'). When omitted, uses file "
            "metadata or defaults to [1,2,3,4,5] for 5-col / [3,4,5] for 3-col."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for m19_results.json and m19_traces.npz.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    results = run_m19_replay(
        bs1_path=args.bs1_path,
        video_preds_npz=args.video_preds_npz,
        b0_preds_npz=args.b0_preds_npz,
        gt_path=args.gt_path,
        output_dir=args.output_dir,
        block_len=args.block_len,
        quota=args.quota,
        offsets=args.offsets,
        random_seeds=args.random_seeds,
        seed=args.seed,
        smooth_k=args.smooth_k,
        cooldown=args.cooldown,
        video_zone_order=args.video_zone_order,
        repo_root=ROOT,
    )
    summary = {
        "gate_status": results["gate_status"],
        "gate_reason": results["gate_reason"],
        "locked_tau": results["locked_thresholds"]["tau"],
        "locked_tau_total": results["locked_thresholds"]["tau_total"],
        "test_sum_mae_visible": {
            k: v["sum_mae_visible"]
            for k, v in results["test_metrics"]["aggregated"]["strategies"].items()
        },
        "relative_improvements": results["test_metrics"]["aggregated"]["relative_improvements"],
        "results_json": str(Path(args.output_dir) / "m19_results.json"),
        "traces_npz": str(Path(args.output_dir) / "m19_traces.npz"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
