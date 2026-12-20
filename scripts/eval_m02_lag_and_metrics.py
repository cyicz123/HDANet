"""Timestamp-aware lag analysis and equal-window paired evaluation for HDANet M02.

Block 0 empirical sign convention (lag is NEGATIVE when signal trails GT):
    For integer ``lag in [-max_lag, +max_lag]`` (default ``[-45, +45]``), compute
    Pearson correlation ``r(lag)`` strictly over timestamp-matched pairs
    ``(t, t + lag)`` where BOTH ``t`` and ``t + lag`` belong to ``eval_indices``.
    For example, if ``signal(t) == gt_total(t - 14)``, then ``signal(t)`` matches
    ``gt_total(t + (-14))`` exactly, yielding ``peak_lag = -14``.

    Crucially, matching by actual timestamp ``t`` NEVER correlates across the 836s
    gap separating Protocol B test segments ``[912..1139]`` and ``[1976..2279]``.
"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import hydra
import numpy as np
import rootutils
import scipy.io as scio
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict
from torch.utils.data import DataLoader

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from scripts.eval_offline import (
    compute_crowd_metrics,
    resolve_and_apply_fusion_ckpt_contract,
    resolve_device,
)
from src.data.causal_wifi_datamodule import (
    CausalWifiDataset,
    DEFAULT_BS1_WIFI_FILE,
    assert_causal_splits_disjoint,
    compute_indices_sha256,
    resolve_inherent_wifi_window_s,
)
from src.data.fusion_datamodule import (
    FusionDataModule,
    get_protocol_b_splits,
    load_labels_array,
    load_split_indices,
    load_wifi_array,
)
from src.models.components.causal_temporal_kernel import (
    CausalTemporalKernel,
    CausalWifiNet,
)
from src.models.components.detection_lenet import DetectionLeNet
from src.models.components.pretrained_utils import (
    _AuthorCompatPickleModule,
    load_pretrained_state_dict,
)
from src.utils import validate_datamodule_model_contract

DELTA_METRICS = (
    "TotalMAE",
    "SumMAE",
    "S1+S2 (U)",
    "S3",
    "Cancel%",
    "peak_lag_pred",
    "peak_lag_signal",
)

LEARNED_KERNELS = ("learned_signed_fir", "learned_signed_dw", "learned_softmax")


def _safe_pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation safely, returning 0.0 for degenerate/constant vectors."""
    if x.size < 2 or y.size < 2 or x.size != y.size:
        return 0.0
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    denom = float(np.sqrt(np.sum(xc * xc) * np.sum(yc * yc)))
    if not np.isfinite(denom) or denom <= 1e-12:
        return 0.0
    r = float(np.sum(xc * yc) / denom)
    if not np.isfinite(r):
        return 0.0
    return float(np.clip(r, -1.0, 1.0))


def compute_timestamp_aware_lag(
    signal: Sequence[float],
    gt_total: Sequence[float],
    timestamps: Sequence[int],
    max_lag: int = 45,
) -> Dict[str, Any]:
    """Compute timestamp-matched Pearson cross-correlation curve and peak lag.

    Sign convention (aligned with Block 0):
        Matches ``signal(t)`` against ``gt_total(t + lag)`` for integer ``lag`` in
        ``[-max_lag, +max_lag]``. A signal lagging behind GT by 14s yields
        ``peak_lag == -14``. Never crosses gaps between disjoint time segments.
    """
    sig_arr = np.asarray(signal, dtype=np.float64).ravel()
    gt_arr = np.asarray(gt_total, dtype=np.float64).ravel()
    ts_arr = np.asarray(timestamps, dtype=np.int64).ravel()
    if not (len(sig_arr) == len(gt_arr) == len(ts_arr)):
        raise ValueError(
            f"Length mismatch in lag computation: signal={len(sig_arr)}, "
            f"gt_total={len(gt_arr)}, timestamps={len(ts_arr)}."
        )
    if len(np.unique(ts_arr)) != len(ts_arr):
        raise ValueError("Duplicate timestamps detected in lag computation.")
    if max_lag < 0:
        raise ValueError(f"max_lag must be >= 0, got {max_lag}.")

    sig_by_t = {int(t): float(v) for t, v in zip(ts_arr.tolist(), sig_arr.tolist())}
    gt_by_t = {int(t): float(v) for t, v in zip(ts_arr.tolist(), gt_arr.tolist())}
    ts_list = sorted(sig_by_t.keys())

    curve: List[Dict[str, Any]] = []
    best_lag = 0
    best_corr = -float("inf")
    best_abs_lag = max_lag + 1
    found_valid = False

    for lag in range(-int(max_lag), int(max_lag) + 1):
        xs: List[float] = []
        ys: List[float] = []
        for t in ts_list:
            t_gt = t + lag
            if t_gt in gt_by_t:
                xs.append(sig_by_t[t])
                ys.append(gt_by_t[t_gt])
        n_pairs = len(xs)
        if n_pairs < 2:
            corr = 0.0
        else:
            corr = _safe_pearson_corr(
                np.asarray(xs, dtype=np.float64),
                np.asarray(ys, dtype=np.float64),
            )
            found_valid = True
        curve.append({"lag": int(lag), "corr": float(corr), "n_pairs": int(n_pairs)})
        if corr > best_corr + 1e-12 or (
            abs(corr - best_corr) <= 1e-12 and abs(lag) < best_abs_lag
        ):
            best_corr = float(corr)
            best_lag = int(lag)
            best_abs_lag = abs(lag)

    if not found_valid:
        best_lag = 0
        best_corr = 0.0

    return {
        "peak_lag": int(best_lag),
        "peak_corr": float(best_corr),
        "max_lag": int(max_lag),
        "lag_curve": curve,
    }


def _extract_display_metrics(metrics: Dict[str, float]) -> Dict[str, float]:
    """Extract canonical display metric names required for M02 Astra comparisons."""
    return {
        "TotalMAE": float(metrics["total_mae"]),
        "SumMAE": float(metrics["sum_zone_mae"]),
        "S1+S2 (U)": float(metrics["unseen_mae"]),
        "S3": float(metrics["s3_mae"]),
        "Cancel%": float(metrics["cancel_ratio"] * 100.0),
    }


def _compute_metric_deltas(
    candidate: Dict[str, Any], baseline: Dict[str, Any]
) -> Dict[str, float]:
    """Return ``candidate - baseline`` for all M02 comparison metrics and lags."""
    deltas: Dict[str, float] = {}
    for key in DELTA_METRICS:
        deltas[key] = float(candidate[key] - baseline[key])
    return deltas


def _resolve_eval_indices(
    split_protocol: str,
    split: str,
    data_dir: str,
    index_file: str,
    causal_k: int,
    inherent_wifi_window_s: int,
) -> np.ndarray:
    if split_protocol == "contiguous_guard":
        tr_idx, va_idx, te_idx = get_protocol_b_splits()
        assert_causal_splits_disjoint(
            tr_idx,
            va_idx,
            te_idx,
            causal_window_k=causal_k,
            inherent_wifi_window_s=inherent_wifi_window_s,
            split_protocol="contiguous_guard",
        )
        split_map = {"train": tr_idx, "val": va_idx, "test": te_idx}
        return split_map[split]
    trainidx, testidx = load_split_indices(os.path.join(data_dir, index_file))
    if split == "train":
        return trainidx
    if split == "test":
        return testidx
    raise ValueError("legacy_swap has no separate val split.")


@torch.no_grad()
def evaluate_wifi_ckpt_m02(
    ckpt_path: str,
    data_dir: str,
    wifi_file: Optional[str] = None,
    label_file: str = "gt_counts.mat",
    index_file: str = "trainidx15rand.mat",
    split_protocol: str = "contiguous_guard",
    split: str = "test",
    causal_k: Optional[int] = None,
    kernel_type: Optional[str] = None,
    exp_tau: Optional[float] = None,
    inherent_wifi_window_s: Optional[int] = None,
    fusion_video_scheme: int = 3,
    video_list: Sequence[int] = (3, 5, 4, 2, 1),
    use_attention: Optional[bool] = None,
    batch_size: int = 256,
    max_lag: int = 45,
    device_arg: str = "auto",
    label: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a unimodal WiFi checkpoint (.pth) with metrics and timestamp-aware lags."""
    raw_ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False,
        pickle_module=_AuthorCompatPickleModule,
    )
    meta = raw_ckpt if isinstance(raw_ckpt, dict) else {}

    eff_protocol = str(meta.get("split_protocol") or split_protocol)
    if split_protocol == "contiguous_guard" and eff_protocol != "contiguous_guard":
        raise RuntimeError(
            f"Split protocol mismatch for {ckpt_path}: expected 'contiguous_guard', "
            f"got {meta.get('split_protocol')!r}."
        )

    eff_wifi_file = str(wifi_file or meta.get("wifi_file") or DEFAULT_BS1_WIFI_FILE)
    eff_k = int(causal_k if causal_k is not None else meta.get("causal_k", 1))
    eff_kernel_type = str(kernel_type or meta.get("kernel_type") or "identity")
    eff_tau = float(
        exp_tau
        if exp_tau is not None
        else (meta.get("exp_tau") if meta.get("exp_tau") is not None else 5.0)
    )
    raw_inherent_w = (
        inherent_wifi_window_s
        if inherent_wifi_window_s is not None
        else meta.get("inherent_wifi_window_s")
    )
    eff_inherent_w = resolve_inherent_wifi_window_s(eff_wifi_file, raw_inherent_w)
    eff_nonneg = bool(meta.get("kernel_nonneg_output", False))
    eff_init_mode = str(meta.get("kernel_init_mode", "recent"))
    eff_dw_hidden = int(meta.get("dw_hidden_channels", 32))
    eff_use_attn = bool(
        use_attention if use_attention is not None else meta.get("use_attention", True)
    )
    eff_seed = meta.get("seed")

    eval_indices = _resolve_eval_indices(
        split_protocol=split_protocol,
        split=split,
        data_dir=data_dir,
        index_file=index_file,
        causal_k=eff_k,
        inherent_wifi_window_s=eff_inherent_w,
    )
    wifi_all = load_wifi_array(os.path.join(data_dir, eff_wifi_file))
    labels_all = load_labels_array(os.path.join(data_dir, label_file))
    raw_gt = scio.loadmat(os.path.join(data_dir, label_file))["gt_counts"]
    gt_total_raw = raw_gt[eval_indices, 5].astype(np.float64)

    dataset = CausalWifiDataset(wifi_all, labels_all, eval_indices, causal_window_k=eff_k)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    kernel = CausalTemporalKernel(
        causal_k=eff_k,
        kernel_type=eff_kernel_type,
        exp_tau=eff_tau,
        init_mode=eff_init_mode,
        nonneg_output=eff_nonneg,
        dw_hidden_channels=eff_dw_hidden,
    )
    lenet = DetectionLeNet(output_size=5, use_attention=eff_use_attn)

    if isinstance(raw_ckpt, dict) and "kernel_state_dict" in raw_ckpt and "wifi_backbone_state_dict" in raw_ckpt:
        kernel.load_state_dict(raw_ckpt["kernel_state_dict"], strict=True)
        lenet.load_state_dict(raw_ckpt["wifi_backbone_state_dict"], strict=True)
    else:
        if eff_kernel_type != "identity" or eff_k != 1:
            raise ValueError(
                f"Checkpoint {ckpt_path} lacks 'kernel_state_dict'/'wifi_backbone_state_dict' "
                f"required for causal evaluation ({eff_kernel_type}, K={eff_k})."
            )
        req = (
            ("conv1.", "conv2.", "tse.", "fc1.", "fc2.", "fc3.")
            if eff_use_attn
            else ("conv1.", "conv2.", "fc1.", "fc2.", "fc3.")
        )
        load_pretrained_state_dict(
            lenet,
            ckpt_path,
            required_prefixes=req,
            expected_split_protocol="contiguous_guard" if split_protocol == "contiguous_guard" else None,
        )

    device = resolve_device(device_arg)
    model = CausalWifiNet(causal_kernel=kernel, lenet=lenet).to(device)
    model.eval()

    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    sig_sum_list: List[np.ndarray] = []

    for bx, by in loader:
        bx_dev = bx.to(device)
        eff_wifi = model.causal_kernel(bx_dev)  # (B, 1, H, W)
        out = model.lenet(eff_wifi)  # (B, 5)
        sig_sum = eff_wifi.sum(dim=(-2, -1)).squeeze(1)  # (B,)
        preds_list.append(out.detach().cpu().numpy())
        targets_list.append(by.numpy())
        sig_sum_list.append(sig_sum.detach().cpu().numpy())

    preds = np.concatenate(preds_list, axis=0).astype(np.float64)
    targets = np.concatenate(targets_list, axis=0).astype(np.float64)
    signal_sums = np.concatenate(sig_sum_list, axis=0).astype(np.float64)
    pred_totals = preds.sum(axis=1)

    computed = compute_crowd_metrics(
        preds=preds,
        targets=targets,
        gt_total_raw=gt_total_raw,
        video_list=list(video_list),
        fusion_video_scheme=int(fusion_video_scheme),
    )
    display_metrics = _extract_display_metrics(computed["metrics"])
    lag_pred = compute_timestamp_aware_lag(
        pred_totals, gt_total_raw, eval_indices, max_lag=max_lag
    )
    lag_sig = compute_timestamp_aware_lag(
        signal_sums, gt_total_raw, eval_indices, max_lag=max_lag
    )

    return {
        "label": label or Path(ckpt_path).stem,
        "mode": "wifi_only",
        "ckpt_path": str(ckpt_path),
        "split_protocol": split_protocol,
        "split": split,
        "wifi_file": eff_wifi_file,
        "causal_k": eff_k,
        "kernel_type": eff_kernel_type,
        "exp_tau": eff_tau if eff_kernel_type == "fixed_trunc_exp" else None,
        "inherent_wifi_window_s": eff_inherent_w,
        "kernel_nonneg_output": eff_nonneg,
        "seed": eff_seed,
        "num_trainable_kernel_params": model.causal_kernel.num_trainable_parameters(),
        "learned_weights": model.causal_kernel.export_kernel_weights(),
        "kernel_info": model.causal_kernel.export_kernel_info(),
        "eval_indices_count": int(len(eval_indices)),
        "eval_indices_sha256": compute_indices_sha256(eval_indices),
        "metrics": computed["metrics"],
        **display_metrics,
        "peak_lag_pred": int(lag_pred["peak_lag"]),
        "peak_corr_pred": float(lag_pred["peak_corr"]),
        "lag_curve_pred": lag_pred["lag_curve"],
        "peak_lag_signal": int(lag_sig["peak_lag"]),
        "peak_corr_signal": float(lag_sig["peak_corr"]),
        "lag_curve_signal": lag_sig["lag_curve"],
        "seen_cameras": computed["seen_cameras"],
        "unseen_zones": computed["unseen_zones"],
        "gt_identity_verified": computed["gt_identity_verified"],
    }


@torch.no_grad()
def evaluate_fusion_ckpt_m02(
    ckpt_path: str,
    experiment: str = "proto_b_m02_causal",
    config_name: str = "train.yaml",
    overrides: Optional[Sequence[str]] = None,
    split: str = "test",
    max_lag: int = 45,
    device_arg: str = "auto",
    label: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a 3V fusion Lightning checkpoint (.ckpt) with metrics and timestamp-aware lags."""
    project_root = rootutils.find_root(indicator=".project-root")
    config_dir = str(project_root / "configs")
    all_overrides = list(overrides or [])
    if experiment:
        all_overrides = [f"experiment={experiment}"] + all_overrides

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name=config_name, overrides=all_overrides)

    with open_dict(cfg):
        cfg.paths.root_dir = str(project_root)
        cfg.data.num_workers = 0
        cfg.data.pin_memory = False

    ckpt, resolved_seed, _ = resolve_and_apply_fusion_ckpt_contract(
        ckpt_path=ckpt_path,
        cfg=cfg,
        overrides=list(overrides or []),
    )

    datamodule: FusionDataModule = hydra.utils.instantiate(cfg.data)
    lit_model = hydra.utils.instantiate(cfg.model)
    validate_datamodule_model_contract(datamodule, lit_model)

    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    lit_model.load_state_dict(state_dict, strict=True)

    device = resolve_device(device_arg)
    lit_model = lit_model.to(device)
    lit_model.eval()

    datamodule.prepare_data()
    datamodule.setup(stage=split)

    if split == "test":
        eval_dataset = datamodule.data_test
    elif split == "val":
        eval_dataset = datamodule.data_val
        if eval_dataset is None:
            raise ValueError("Validation split is empty.")
    elif split == "train":
        eval_dataset = datamodule.data_train
    else:
        raise ValueError(f"Unsupported split: {split}")

    if eval_dataset is None:
        raise RuntimeError(f"Dataset for split {split!r} is not initialized.")

    # P2-1: Always force shuffle=False regardless of datamodule shuffle_train setting
    # so predictions remain strictly 1-to-1 aligned with eval_indices.
    loader = DataLoader(
        dataset=eval_dataset,
        batch_size=int(datamodule.batch_size_per_device),
        num_workers=0,
        pin_memory=False,
        shuffle=False,
    )

    eval_indices = np.asarray(datamodule.split_indices[split], dtype=np.int64)
    raw_gt = scio.loadmat(os.path.join(datamodule.hparams.data_dir, datamodule.hparams.label_file))[
        "gt_counts"
    ]
    gt_total_raw = raw_gt[eval_indices, 5].astype(np.float64)

    has_causal_kernel = hasattr(lit_model.net, "causal_kernel")
    preds_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    sig_sum_list: List[np.ndarray] = []

    for (wdm, vid), target in loader:
        wdm_dev = wdm.to(device)
        vid_dev = vid.to(device)
        if has_causal_kernel:
            eff_wifi = lit_model.net.causal_kernel(wdm_dev)
            out = lit_model.net.fusion_net((eff_wifi, vid_dev))
            sig_sum = eff_wifi.sum(dim=(-2, -1)).squeeze(1)
        else:
            out = lit_model((wdm_dev, vid_dev))
            sig_sum = wdm_dev[:, -1:, :, :].sum(dim=(-2, -1)).squeeze(1)
        preds_list.append(out.detach().cpu().numpy())
        targets_list.append(target.numpy())
        sig_sum_list.append(sig_sum.detach().cpu().numpy())

    preds = np.concatenate(preds_list, axis=0).astype(np.float64)
    targets = np.concatenate(targets_list, axis=0).astype(np.float64)
    signal_sums = np.concatenate(sig_sum_list, axis=0).astype(np.float64)
    pred_totals = preds.sum(axis=1)

    computed = compute_crowd_metrics(
        preds=preds,
        targets=targets,
        gt_total_raw=gt_total_raw,
        video_list=list(datamodule.hparams.video_list),
        fusion_video_scheme=int(datamodule.hparams.fusion_video_scheme),
    )
    display_metrics = _extract_display_metrics(computed["metrics"])
    lag_pred = compute_timestamp_aware_lag(
        pred_totals, gt_total_raw, eval_indices, max_lag=max_lag
    )
    lag_sig = compute_timestamp_aware_lag(
        signal_sums, gt_total_raw, eval_indices, max_lag=max_lag
    )

    if has_causal_kernel:
        eff_k = int(lit_model.net.causal_k)
        eff_kernel_type = str(lit_model.net.kernel_type)
        eff_tau = float(lit_model.net.exp_tau) if eff_kernel_type == "fixed_trunc_exp" else None
        learned_weights = lit_model.net.export_kernel_weights()
        kernel_info = lit_model.net.export_kernel_info()
        num_k_params = lit_model.net.causal_kernel.num_trainable_parameters()
    else:
        eff_k = int(getattr(datamodule.hparams, "causal_window_k", 1))
        eff_kernel_type = "identity"
        eff_tau = None
        learned_weights = [0.0] * (eff_k - 1) + [1.0]
        kernel_info = {"kernel_type": "identity", "causal_k": eff_k, "effective_weights": learned_weights}
        num_k_params = 0

    return {
        "label": label or Path(ckpt_path).stem,
        "mode": "fusion",
        "ckpt_path": str(ckpt_path),
        "experiment": experiment,
        "split_protocol": str(datamodule.hparams.split_protocol),
        "split": split,
        "wifi_file": str(datamodule.hparams.wifi_file),
        "causal_k": eff_k,
        "kernel_type": eff_kernel_type,
        "exp_tau": eff_tau,
        "inherent_wifi_window_s": resolve_inherent_wifi_window_s(
            str(datamodule.hparams.wifi_file),
            getattr(datamodule.hparams, "inherent_wifi_window_s", None),
        ),
        "seed": resolved_seed,
        "num_trainable_kernel_params": int(num_k_params),
        "learned_weights": learned_weights,
        "kernel_info": kernel_info,
        "eval_indices_count": int(len(eval_indices)),
        "eval_indices_sha256": compute_indices_sha256(eval_indices),
        "metrics": computed["metrics"],
        **display_metrics,
        "peak_lag_pred": int(lag_pred["peak_lag"]),
        "peak_corr_pred": float(lag_pred["peak_corr"]),
        "lag_curve_pred": lag_pred["lag_curve"],
        "peak_lag_signal": int(lag_sig["peak_lag"]),
        "peak_corr_signal": float(lag_sig["peak_corr"]),
        "lag_curve_signal": lag_sig["lag_curve"],
        "seen_cameras": computed["seen_cameras"],
        "unseen_zones": computed["unseen_zones"],
        "gt_identity_verified": computed["gt_identity_verified"],
    }


def _norm_tau_for_key(kernel_type: str, exp_tau: Any) -> Optional[float]:
    if str(kernel_type) != "fixed_trunc_exp" or exp_tau is None:
        return None
    return round(float(exp_tau), 12)


def _fmt_tau_token(tau: Optional[float]) -> str:
    if tau is None:
        return "none"
    # Produce stable decimal token (e.g. 2.0 -> "2.0", 5.0 -> "5.0", 3.5 -> "3.5").
    s = f"{float(tau):.12g}"
    if "." not in s and "e" not in s and "E" not in s:
        s = f"{s}.0"
    return s


def _run_sort_key(r: Dict[str, Any]) -> Tuple[Any, ...]:
    tau = _norm_tau_for_key(str(r["kernel_type"]), r.get("exp_tau"))
    seed = r.get("seed")
    return (
        str(r["mode"]),
        int(r["causal_k"]),
        str(r["kernel_type"]),
        (-1 if tau is None else 0, 0.0 if tau is None else float(tau)),
        (0, 0) if seed is None else (1, int(seed)),
        str(r.get("label", "")),
    )


def _select_baseline(
    target_run: Dict[str, Any],
    candidates: Sequence[Dict[str, Any]],
    family_desc: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Order-independent seed-aware baseline selection (rejects ambiguous multi-seed sets)."""
    if not candidates:
        return None, None
    target_seed = target_run.get("seed")
    if target_seed is not None:
        exact = [b for b in candidates if b.get("seed") == target_seed]
        if len(exact) == 1:
            return exact[0], "exact_seed"
        if len(exact) > 1:
            raise ValueError(
                f"Ambiguous duplicate baselines matching seed={target_seed!r} for {family_desc}."
            )
    if len(candidates) == 1:
        return candidates[0], "single_baseline"
    avail_seeds = [b.get("seed") for b in sorted(candidates, key=_run_sort_key)]
    raise ValueError(
        f"Ambiguous multi-seed baseline for {family_desc}: target run {target_run.get('label')!r} "
        f"(seed={target_seed!r}) does not match any of the available baseline seeds {avail_seeds}. "
        f"Provide a matching seed baseline or disambiguate the manifest."
    )


def build_paired_summary(runs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Verify identical evaluation timestamps and build order-independent seed-paired summaries."""
    if not runs:
        raise ValueError("Cannot build paired summary from an empty run list.")

    ref_sha = runs[0]["eval_indices_sha256"]
    ref_count = runs[0]["eval_indices_count"]
    for r in runs[1:]:
        if r["eval_indices_sha256"] != ref_sha or r["eval_indices_count"] != ref_count:
            raise ValueError(
                f"Evaluation index mismatch across paired runs: "
                f"{runs[0]['label']!r} has (count={ref_count}, sha256={ref_sha}), "
                f"but {r['label']!r} has (count={r['eval_indices_count']}, sha256={r['eval_indices_sha256']})."
            )

    # Duplicate detection keyed on (mode, causal_k, kernel_type, exp_tau, seed).
    seen_keys: Dict[Tuple[Any, ...], str] = {}
    for r in runs:
        dup_key = (
            str(r["mode"]),
            int(r["causal_k"]),
            str(r["kernel_type"]),
            _norm_tau_for_key(str(r["kernel_type"]), r.get("exp_tau")),
            r.get("seed"),
        )
        if dup_key in seen_keys:
            raise ValueError(
                f"Duplicate run key detected in paired summary {dup_key!r}: "
                f"{seen_keys[dup_key]!r} conflicts with {r.get('label')!r}."
            )
        seen_keys[dup_key] = str(r.get("label", ""))

    # Sort canonically so output is 100% invariant to input manifest row order.
    sorted_runs = sorted(runs, key=_run_sort_key)

    by_k: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    identity_k1_by_mode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in sorted_runs:
        k = int(r["causal_k"])
        by_k[k].append(r)
        if k == 1 and str(r["kernel_type"]) == "identity":
            identity_k1_by_mode[str(r["mode"])].append(r)

    paired_by_k: Dict[str, Any] = {}
    for k in sorted(by_k.keys()):
        k_runs = sorted(by_k[k], key=_run_sort_key)
        baselines_by_mode: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        exp_by_mode_and_tau: Dict[str, Dict[Optional[float], List[Dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for r in k_runs:
            mode = str(r["mode"])
            kt = str(r["kernel_type"])
            if kt in ("identity", "fixed_uniform"):
                baselines_by_mode[mode][kt].append(r)
            elif kt == "fixed_trunc_exp":
                tau_norm = _norm_tau_for_key(kt, r.get("exp_tau"))
                exp_by_mode_and_tau[mode][tau_norm].append(r)

        comparisons: List[Dict[str, Any]] = []
        for r in k_runs:
            if str(r["kernel_type"]) not in LEARNED_KERNELS:
                continue
            mode = str(r["mode"])
            deltas: Dict[str, Dict[str, float]] = {}
            pairing_modes: Dict[str, str] = {}

            for b_type in ("identity", "fixed_uniform"):
                cands = baselines_by_mode.get(mode, {}).get(b_type, [])
                matched, p_mode = _select_baseline(
                    r, cands, family_desc=f"(mode={mode!r}, K={k}, kernel={b_type!r})"
                )
                if matched is not None and p_mode is not None:
                    d_key = f"vs_{b_type}"
                    deltas[d_key] = _compute_metric_deltas(r, matched)
                    pairing_modes[d_key] = p_mode

            tau_groups = exp_by_mode_and_tau.get(mode, {})
            sorted_taus = sorted(
                tau_groups.keys(), key=lambda t: (-1.0 if t is None else float(t))
            )
            single_tau_matched: Optional[Tuple[Dict[str, Any], str]] = None
            for tau_val in sorted_taus:
                cands = tau_groups[tau_val]
                matched, p_mode = _select_baseline(
                    r,
                    cands,
                    family_desc=(
                        f"(mode={mode!r}, K={k}, kernel='fixed_trunc_exp', exp_tau={tau_val!r})"
                    ),
                )
                if matched is not None and p_mode is not None:
                    t_key = (
                        f"vs_fixed_trunc_exp_tau{_fmt_tau_token(tau_val)}"
                        if tau_val is not None
                        else "vs_fixed_trunc_exp"
                    )
                    deltas[t_key] = _compute_metric_deltas(r, matched)
                    pairing_modes[t_key] = p_mode
                    if len(sorted_taus) == 1:
                        single_tau_matched = (matched, p_mode)

            if single_tau_matched is not None:
                m_run, m_mode = single_tau_matched
                deltas.setdefault("vs_fixed_trunc_exp", _compute_metric_deltas(r, m_run))
                pairing_modes.setdefault("vs_fixed_trunc_exp", m_mode)

            if "vs_identity" not in deltas and identity_k1_by_mode.get(mode):
                matched_k1, p_mode_k1 = _select_baseline(
                    r,
                    identity_k1_by_mode[mode],
                    family_desc=f"(mode={mode!r}, K=1, kernel='identity')",
                )
                if matched_k1 is not None and p_mode_k1 is not None:
                    deltas["vs_identity_k1"] = _compute_metric_deltas(r, matched_k1)
                    pairing_modes["vs_identity_k1"] = p_mode_k1

            comparisons.append(
                {
                    "label": r["label"],
                    "mode": mode,
                    "kernel_type": r["kernel_type"],
                    "causal_k": k,
                    "seed": r.get("seed"),
                    "TotalMAE": r["TotalMAE"],
                    "SumMAE": r["SumMAE"],
                    "S1+S2 (U)": r["S1+S2 (U)"],
                    "S3": r["S3"],
                    "Cancel%": r["Cancel%"],
                    "peak_lag_pred": r["peak_lag_pred"],
                    "peak_lag_signal": r["peak_lag_signal"],
                    "deltas": {dk: deltas[dk] for dk in sorted(deltas.keys())},
                    "pairing_modes": {dk: pairing_modes[dk] for dk in sorted(pairing_modes.keys())},
                }
            )

        paired_by_k[str(k)] = {
            "causal_k": int(k),
            "num_runs": len(k_runs),
            "runs": [
                {
                    "label": r["label"],
                    "mode": r["mode"],
                    "kernel_type": r["kernel_type"],
                    "exp_tau": r.get("exp_tau"),
                    "seed": r.get("seed"),
                    "TotalMAE": r["TotalMAE"],
                    "SumMAE": r["SumMAE"],
                    "S1+S2 (U)": r["S1+S2 (U)"],
                    "S3": r["S3"],
                    "Cancel%": r["Cancel%"],
                    "peak_lag_pred": r["peak_lag_pred"],
                    "peak_corr_pred": r["peak_corr_pred"],
                    "peak_lag_signal": r["peak_lag_signal"],
                    "peak_corr_signal": r["peak_corr_signal"],
                    "num_trainable_kernel_params": r["num_trainable_kernel_params"],
                    "learned_weights": r["learned_weights"],
                }
                for r in k_runs
            ],
            "comparisons": comparisons,
        }

    return {
        "eval_indices_count": int(ref_count),
        "eval_indices_sha256": str(ref_sha),
        "num_runs": len(sorted_runs),
        "sign_convention": "negative_lag_means_signal_trails_gt (corr(signal[t], gt_total[t + lag]))",
        "runs": sorted_runs,
        "paired_by_k": paired_by_k,
    }


def _load_manifest_entries(manifest_path: str) -> List[Dict[str, Any]]:
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("runs"), list):
        return raw["runs"]
    raise ValueError(
        f"Manifest {manifest_path} must be a JSON list or an object with a 'runs' list."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Timestamp-aware lag analysis and equal-window paired evaluation for HDANet M02 "
            "(bs1 is a ~30s sliding-window MAC density map with -14s lag, NOT a 1s raw packet map)."
        )
    )
    parser.add_argument("--manifest", type=str, default=None, help="JSON manifest describing batch runs.")
    parser.add_argument(
        "--wifi-ckpt",
        action="append",
        default=[],
        help="Path to unimodal causal WiFi checkpoint (.pth); repeatable.",
    )
    parser.add_argument(
        "--fusion-ckpt",
        action="append",
        default=[],
        help="Path to 3V CausalFusionNet Lightning checkpoint (.ckpt); repeatable.",
    )
    parser.add_argument("--experiment", type=str, default="proto_b_m02_causal")
    parser.add_argument("--config-name", type=str, default="train.yaml")
    parser.add_argument(
        "--override",
        "-o",
        action="append",
        default=[],
        help="Hydra override for --fusion-ckpt runs (repeatable).",
    )
    parser.add_argument("--data-dir", type=str, default="data/adca")
    parser.add_argument("--wifi-file", type=str, default=None)
    parser.add_argument("--label-file", type=str, default="gt_counts.mat")
    parser.add_argument("--index-file", type=str, default="trainidx15rand.mat")
    parser.add_argument(
        "--split-protocol",
        choices=["legacy_swap", "contiguous_guard"],
        default="contiguous_guard",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--fusion-video-scheme", type=int, default=3)
    parser.add_argument("--video-list", type=int, nargs="+", default=[3, 5, 4, 2, 1])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-lag", type=int, default=45)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-json", type=str, required=True)
    args = parser.parse_args()

    if not args.manifest and not args.wifi_ckpt and not args.fusion_ckpt:
        parser.error("Provide at least one of --manifest, --wifi-ckpt, or --fusion-ckpt.")

    results: List[Dict[str, Any]] = []

    if args.manifest:
        for entry in _load_manifest_entries(args.manifest):
            mode = str(entry.get("mode", "wifi_only"))
            if mode == "wifi_only":
                results.append(
                    evaluate_wifi_ckpt_m02(
                        ckpt_path=entry["ckpt_path"],
                        data_dir=entry.get("data_dir", args.data_dir),
                        wifi_file=entry.get("wifi_file", args.wifi_file),
                        label_file=entry.get("label_file", args.label_file),
                        index_file=entry.get("index_file", args.index_file),
                        split_protocol=entry.get("split_protocol", args.split_protocol),
                        split=entry.get("split", args.split),
                        causal_k=entry.get("causal_k"),
                        kernel_type=entry.get("kernel_type"),
                        exp_tau=entry.get("exp_tau"),
                        inherent_wifi_window_s=entry.get("inherent_wifi_window_s"),
                        fusion_video_scheme=int(entry.get("fusion_video_scheme", args.fusion_video_scheme)),
                        video_list=entry.get("video_list", args.video_list),
                        use_attention=entry.get("use_attention"),
                        batch_size=int(entry.get("batch_size", args.batch_size)),
                        max_lag=int(entry.get("max_lag", args.max_lag)),
                        device_arg=entry.get("device", args.device),
                        label=entry.get("label"),
                    )
                )
            elif mode == "fusion":
                results.append(
                    evaluate_fusion_ckpt_m02(
                        ckpt_path=entry["ckpt_path"],
                        experiment=entry.get("experiment", args.experiment),
                        config_name=entry.get("config_name", args.config_name),
                        overrides=entry.get("overrides", args.override),
                        split=entry.get("split", args.split),
                        max_lag=int(entry.get("max_lag", args.max_lag)),
                        device_arg=entry.get("device", args.device),
                        label=entry.get("label"),
                    )
                )
            else:
                raise ValueError(f"Unsupported manifest run mode {mode!r}.")

    for wp in args.wifi_ckpt:
        results.append(
            evaluate_wifi_ckpt_m02(
                ckpt_path=wp,
                data_dir=args.data_dir,
                wifi_file=args.wifi_file,
                label_file=args.label_file,
                index_file=args.index_file,
                split_protocol=args.split_protocol,
                split=args.split,
                fusion_video_scheme=args.fusion_video_scheme,
                video_list=args.video_list,
                batch_size=args.batch_size,
                max_lag=args.max_lag,
                device_arg=args.device,
            )
        )

    for fp in args.fusion_ckpt:
        results.append(
            evaluate_fusion_ckpt_m02(
                ckpt_path=fp,
                experiment=args.experiment,
                config_name=args.config_name,
                overrides=args.override,
                split=args.split,
                max_lag=args.max_lag,
                device_arg=args.device,
            )
        )

    summary = build_paired_summary(results)
    if len(results) == 1:
        # Expose top-level convenience fields for single-run consumers while retaining paired_by_k.
        single = results[0]
        output: Dict[str, Any] = {
            **single,
            "paired_by_k": summary["paired_by_k"],
            "sign_convention": summary["sign_convention"],
            "num_runs": 1,
        }
    else:
        output = summary

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
