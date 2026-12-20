import ast
import json
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import h5py
import hydra
import lightning as L
import numpy as np
import pytest
import rootutils
import scipy.io as scio
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import ListConfig, OmegaConf
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from src.data.causal_calib_datamodule import (
    CausalCalibDataModule,
    CausalCalibDataset,
    build_causal_windows,
    extract_visible_camera_predictions,
    load_frozen_video_models,
    split_into_contiguous_blocks,
    verify_vis_anchor_parity,
)
from src.data.fusion_datamodule import (
    PROTOCOL_B_GUARD_BLOCKS,
    TOTAL_TIMESTEPS,
    blocks_to_indices,
    get_protocol_b_splits,
)
from src.models.components.detection_resnet import DetectionResNet34
from src.models.components.ridge_spillover_calib import (
    SpilloverRidgeCalibNet,
    closed_form_ridge_alpha,
)
from src.models.ridge_calib_module import RidgeCalibLitModule

ROOT = rootutils.find_root(indicator=".project-root")

NEW_PY_FILES = [
    ROOT / "src" / "data" / "causal_calib_datamodule.py",
    ROOT / "src" / "models" / "components" / "ridge_spillover_calib.py",
    ROOT / "src" / "models" / "ridge_calib_module.py",
    ROOT / "scripts" / "eval_r3_ridge_calib.py",
    ROOT / "tests" / "test_r3_ridge_calib.py",
]

EXPERIMENT_CONFIGS = (
    "proto_b_r3_pure_physics",
    "proto_b_r3_bounded_residual",
    "proto_b_r3_ratecount_static",
    "proto_b_r3_no_sink",
    "proto_b_r3_blackbox_mlp",
)


def _write_hdf5_wifi(path: Path, arr_t_h_w: np.ndarray) -> None:
    """Write HDF5 v7.3 MAT file matching MATLAB des_maps transpose convention."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        # fusion_datamodule.load_wifi_array applies np.transpose(data_file["des_maps"])
        f.create_dataset("des_maps", data=np.transpose(arr_t_h_w).astype(np.float32))


def _write_synthetic_adca_env(
    base_dir: Path,
    cameras: Sequence[int] = (3, 4, 5),
) -> Tuple[Path, List[str]]:
    """Create a complete synthetic ADCA dataset + Protocol B camera checkpoints on disk."""
    rng = np.random.default_rng(2026)
    data_dir = base_dir / "adca"
    img_dir = data_dir / "imgdata"
    ckpt_dir = base_dir / "pretrain_proto_b"
    r1_dir = data_dir / "R1_desmaps_raps"
    img_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    r1_dir.mkdir(parents=True, exist_ok=True)

    # Legacy train/test index file (with swap convention expected by load_split_indices)
    perm = rng.permutation(TOTAL_TIMESTEPS).astype(np.int64)
    raw_train = np.sort(perm[:1140])
    raw_test = np.sort(perm[1140:])
    with h5py.File(data_dir / "trainidx15rand.mat", "w") as f:
        f.create_dataset("trainidx", data=raw_train.reshape(1, -1))
        f.create_dataset("testidx", data=raw_test.reshape(1, -1))
    # After legacy swap: trainidx = raw_test, testidx = raw_train
    trainidx, testidx = raw_test, raw_train

    # Ground-truth counts with exact sum(S1..S5) == Total invariant
    t_grid = np.linspace(0.0, 4.0 * np.pi, TOTAL_TIMESTEPS, dtype=np.float32)
    counts = np.zeros((TOTAL_TIMESTEPS, 6), dtype=np.int64)
    for z in range(5):
        wave = 6.0 + 4.0 * np.sin(t_grid + 0.7 * z) + rng.integers(-1, 2, size=TOTAL_TIMESTEPS)
        counts[:, z] = np.clip(np.round(wave), 1, 25).astype(np.int64)
    counts[:, 5] = counts[:, :5].sum(axis=1)
    scio.savemat(data_dir / "gt_counts.mat", {"gt_counts": counts})

    # Synthetic WiFi density maps shaped (2280, 140, 80)
    wifi_bs1 = rng.uniform(0.05, 0.5, size=(TOTAL_TIMESTEPS, 140, 80)).astype(np.float32)
    scale = (1.0 + 0.5 * np.sin(t_grid)).astype(np.float32)[:, None, None]
    wifi_bs1 = wifi_bs1 * scale
    wifi_sw60 = np.clip(wifi_bs1 * 0.9 + 0.02, 0.0, None).astype(np.float32)
    _write_hdf5_wifi(data_dir / "des_maps_wifi_fz15_sigma2_bs1.mat", wifi_bs1)
    _write_hdf5_wifi(data_dir / "des_maps_wifi_fz15_sigma2_sw60.mat", wifi_sw60)

    # Synthetic R1 AP-dropout maps (rap4, rap6, rap10)
    for rap_k, mult in (("rap4", 0.4), ("rap6", 0.6), ("rap10", 1.0)):
        _write_hdf5_wifi(r1_dir / f"des_maps_{rap_k}.mat", wifi_bs1 * mult)

    # Synthetic video tensors shaped (1140, 3, 80, 160) float32 in [0.0, 1.0]
    for cam_id in cameras:
        vid_tr = rng.uniform(0.0, 1.0, size=(len(trainidx), 3, 80, 160)).astype(np.float32)
        vid_te = rng.uniform(0.0, 1.0, size=(len(testidx), 3, 80, 160)).astype(np.float32)
        torch.save(vid_tr, img_dir / f"crop_video{cam_id}_80x160_train.pt")
        torch.save(vid_te, img_dir / f"crop_video{cam_id}_80x160_test.pt")

    # Deterministic Protocol B DetectionResNet34 checkpoints
    gen = torch.Generator().manual_seed(123)
    video_ckpts: List[str] = []
    for cam_id in cameras:
        model = DetectionResNet34(output_size=1, use_attention=True)
        with torch.no_grad():
            model.fc.bias.fill_(float(cam_id + 1))
            for p in model.parameters():
                if p.requires_grad and p.ndim >= 2:
                    p.mul_(0.1)
                elif p is model.fc.weight:
                    p.copy_(torch.randn(p.shape, generator=gen) * 0.01)
        ckpt_path = ckpt_dir / f"video_resnet_v{cam_id}_proto_b.pth"
        torch.save(
            {
                "model": model.state_dict(),
                "split_protocol": "contiguous_guard",
                "modality": "video",
                "camera_id": int(cam_id),
            },
            ckpt_path,
        )
        video_ckpts.append(str(ckpt_path))

    return data_dir, video_ckpts


# ---------------------------------------------------------------------------
# 1. Strict causal window: ZERO cross-block & ZERO cross-split overlap
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("window_len", [1, 5, 15, 30])
@pytest.mark.parametrize("pad_mode", ["truncate_mask", "repeat_first"])
def test_causal_windows_zero_cross_block_and_split_overlap(
    window_len: int, pad_mode: str
) -> None:
    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    guard_set = set(blocks_to_indices(PROTOCOL_B_GUARD_BLOCKS).tolist())

    # Exact Protocol B contiguous blocks
    assert split_into_contiguous_blocks(tr_idx) == [(0, 835), (1520, 1899)]
    assert split_into_contiguous_blocks(va_idx) == [(1216, 1443)]
    assert split_into_contiguous_blocks(te_idx) == [(912, 1139), (1976, 2279)]

    split_raw_sets: Dict[str, set] = {}
    for split_name, indices in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        blocks = split_into_contiguous_blocks(indices)
        split_set = set(indices.tolist())
        ts_to_block = {}
        for b_id, (b_start, b_end) in enumerate(blocks):
            for ts in range(b_start, b_end + 1):
                ts_to_block[ts] = (b_id, b_start, b_end)

        target_ts, win_ts, win_mask = build_causal_windows(
            indices=indices, window_len=window_len, pad_mode=pad_mode
        )
        assert len(target_ts) == len(indices)
        assert win_ts.shape == (len(indices), window_len)
        assert win_mask.shape == (len(indices), window_len)

        seen_raw = set()
        for i in range(len(target_ts)):
            t = int(target_ts[i])
            b_id, b_start, b_end = ts_to_block[t]
            row_ts = win_ts[i]
            row_m = win_mask[i]

            assert int(row_ts[-1]) == t
            assert float(row_m[-1]) == 1.0
            assert np.all(row_ts <= t), f"Non-causal timestamp in {split_name} at t={t}: {row_ts}"
            assert np.all(row_ts >= b_start) and np.all(row_ts <= b_end), (
                f"Cross-block leak in {split_name} at t={t}: {row_ts} vs [{b_start}, {b_end}]"
            )
            for tau in row_ts.tolist():
                assert tau in split_set
                assert tau not in guard_set
                assert ts_to_block[tau][0] == b_id
                seen_raw.add(tau)

            if pad_mode == "truncate_mask":
                n_real = min(window_len, t - b_start + 1)
                n_pad = window_len - n_real
                if n_pad > 0:
                    assert np.all(row_m[:n_pad] == 0.0)
                    assert np.all(row_ts[:n_pad] == b_start)
                assert np.all(row_m[n_pad:] == 1.0)
            else:
                assert np.all(row_m == 1.0)

        split_raw_sets[split_name] = seen_raw

    # ZERO raw-second overlap across splits
    assert len(split_raw_sets["train"] & split_raw_sets["val"]) == 0
    assert len(split_raw_sets["train"] & split_raw_sets["test"]) == 0
    assert len(split_raw_sets["val"] & split_raw_sets["test"]) == 0


# ---------------------------------------------------------------------------
# 2. Cached frozen visual anchor parity with live DetectionResNet34 (< 1e-5)
# ---------------------------------------------------------------------------
def test_cached_vis_anchor_parity_and_protocol_b_guard(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    num_t = 32
    full_videos = [
        rng.uniform(0.0, 1.0, size=(num_t, 3, 80, 160)).astype(np.float32) for _ in range(3)
    ]
    ckpt_paths: List[str] = []
    for cam_id in (3, 5, 4):
        m = DetectionResNet34(output_size=1, use_attention=True)
        p = tmp_path / f"video_resnet_v{cam_id}_proto_b.pth"
        torch.save(
            {
                "model": m.state_dict(),
                "split_protocol": "contiguous_guard",
                "camera_id": cam_id,
            },
            p,
        )
        ckpt_paths.append(str(p))

    models = load_frozen_video_models(
        video_ckpts=ckpt_paths,
        visible_cameras=(3, 5, 4),
        expected_split_protocol="contiguous_guard",
        use_attention=True,
        device="cpu",
    )
    cached = extract_visible_camera_predictions(
        full_videos_by_cam=full_videos,
        models=models,
        batch_size=8,
        device="cpu",
    )
    assert cached.shape == (num_t, 3)
    max_diff = verify_vis_anchor_parity(
        cached_vis_preds=cached,
        full_videos_by_cam=full_videos,
        models=models,
        timestamps=[0, 5, 13, 21, 31],
        device="cpu",
    )
    assert max_diff < 1e-5, f"Cached vs live ResNet34 drift too large: {max_diff}"

    # Legacy Protocol A filename must be rejected under Protocol B
    legacy_p = tmp_path / "video_resnet34_v3_sa.pth"
    torch.save(
        {"model": models[0].state_dict(), "split_protocol": "contiguous_guard"},
        legacy_p,
    )
    with pytest.raises(ValueError, match="Protocol B leakage guard"):
        load_frozen_video_models(
            video_ckpts=[str(legacy_p), ckpt_paths[1], ckpt_paths[2]],
            visible_cameras=(3, 5, 4),
            expected_split_protocol="contiguous_guard",
        )


# ---------------------------------------------------------------------------
# 3. Simplex mask constraint (6 channels with sink, 5 channels without sink)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("use_sink,expected_c", [(True, 6), (False, 5)])
def test_simplex_masks_exact_sum_to_one(use_sink: bool, expected_c: int) -> None:
    net = SpilloverRidgeCalibNet(mode="pure_physics", use_spillover_sink=use_sink)
    with torch.no_grad():
        torch.manual_seed(99)
        net.mask_logits.copy_(torch.randn_like(net.mask_logits) * 2.5)
    masks = net.get_masks()
    assert masks.shape == (expected_c, 35, 20)
    assert torch.all(masks >= 0.0) and torch.all(masks <= 1.0)
    max_err = float(torch.max(torch.abs(masks.sum(dim=0) - 1.0)).item())
    assert max_err < 1e-6, f"Simplex sum violation: {max_err}"


# ---------------------------------------------------------------------------
# 4. Differentiable ridge exactness vs NumPy, gradients, w->0, & all modes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("use_zone_gain", [False, True])
def test_ridge_closed_form_numpy_parity_and_gradients(use_zone_gain: bool) -> None:
    rng = np.random.default_rng(42)
    B, L, K = 6, 10, 3
    gamma = 0.85
    alpha_min, alpha_max = 0.05, 50.0
    lambda_r_val = 2.3
    alpha_0_val = 1.7

    vis_masses_np = rng.uniform(0.1, 4.0, size=(B, L, K)).astype(np.float64)
    vis_preds_np = rng.uniform(1.0, 15.0, size=(B, L, K)).astype(np.float64)
    valid_mask_np = np.ones((B, L), dtype=np.float64)
    valid_mask_np[0, :4] = 0.0
    valid_mask_np[2, :7] = 0.0

    # Manual NumPy closed-form ridge
    weights = np.array([gamma ** (L - 1 - tau) for tau in range(L)], dtype=np.float64)
    omega = weights[None, :] * valid_mask_np
    num = np.sum(omega[:, :, None] * vis_masses_np * vis_preds_np, axis=(1, 2)) + lambda_r_val * alpha_0_val
    den = np.sum(omega[:, :, None] * (vis_masses_np ** 2), axis=(1, 2)) + lambda_r_val
    alpha_np = np.clip(num / den, alpha_min, alpha_max)

    alpha_pt = closed_form_ridge_alpha(
        vis_masses=torch.from_numpy(vis_masses_np).double(),
        vis_preds=torch.from_numpy(vis_preds_np).double(),
        valid_mask=torch.from_numpy(valid_mask_np).double(),
        gamma=gamma,
        lambda_r=torch.tensor(lambda_r_val, dtype=torch.float64),
        alpha_0=torch.tensor(alpha_0_val, dtype=torch.float64),
        alpha_min=alpha_min,
        alpha_max=alpha_max,
    ).numpy()
    assert float(np.max(np.abs(alpha_pt - alpha_np))) < 1e-6

    # Verify full network forward matches manual NumPy ridge formula end-to-end
    net = SpilloverRidgeCalibNet(
        mode="pure_physics",
        encoder_type="cnn",
        use_spillover_sink=True,
        use_zone_gain=use_zone_gain,
        learn_ridge_params=True,
        gamma=gamma,
        init_lambda_r=lambda_r_val,
        init_alpha_0=alpha_0_val,
        alpha_min=alpha_min,
        alpha_max=alpha_max,
    )
    torch.manual_seed(11)
    with torch.no_grad():
        net.mask_logits.copy_(torch.randn_like(net.mask_logits) * 0.5)
        if use_zone_gain and net.zone_gain_logits is not None:
            net.zone_gain_logits.copy_(torch.tensor([0.3, -0.2, 0.5, -0.4, 0.1]))

    wifi_win = torch.from_numpy(rng.uniform(0.0, 2.0, size=(B, L, 1, 140, 80)).astype(np.float32))
    vis_win = torch.from_numpy(vis_preds_np.astype(np.float32))
    mask_t = torch.from_numpy(valid_mask_np.astype(np.float32))
    win_ts = torch.arange(L, dtype=torch.int64).unsqueeze(0).expand(B, L) + 100

    out = net(wifi_win, vis_win, mask_t, win_ts)

    # Recompute alpha_t in NumPy directly from encoder density, masks, and gains
    with torch.no_grad():
        density, _ = net.encoder(wifi_win.reshape(B * L, 1, 140, 80))
        d_np = density.reshape(B, L, 35, 20).numpy().astype(np.float64)
        m_np = net.get_masks().numpy().astype(np.float64)
        g_np = net.get_zone_gains().numpy().astype(np.float64)
    if use_zone_gain:
        assert abs(float(np.mean(g_np[net.seen_indices])) - 1.0) < 1e-6
    else:
        assert np.allclose(g_np, 1.0)
    w5 = np.einsum("blhw,zhw->blz", d_np, m_np[1:6]) + net.mass_eps
    eff_w = w5[:, :, net.seen_indices] * g_np[None, None, net.seen_indices]
    num2 = np.sum(omega[:, :, None] * eff_w * vis_preds_np, axis=(1, 2)) + lambda_r_val * alpha_0_val
    den2 = np.sum(omega[:, :, None] * (eff_w ** 2), axis=(1, 2)) + lambda_r_val
    alpha_expected = np.clip(num2 / den2, alpha_min, alpha_max)
    assert float(np.max(np.abs(out["alpha_t"].detach().numpy() - alpha_expected))) < 1e-6

    # Visible zones preserve exact frozen visual anchors when visible_residual=False
    assert float(torch.max(torch.abs(out["preds"][:, net.seen_indices] - vis_win[:, -1, :])).detach().item()) == 0.0

    # Non-zero gradients reach mask_logits, encoder, log_lambda_r, log_alpha_0, zone_gain_logits
    target = torch.from_numpy(rng.uniform(1.0, 15.0, size=(B, 5)).astype(np.float32))
    loss = (
        torch.nn.functional.l1_loss(out["vis_wifi_preds"], target[:, net.seen_indices])
        + torch.nn.functional.l1_loss(out["preds"][:, net.unseen_indices], target[:, net.unseen_indices])
        + 0.05 * out["alpha_smooth_loss"]
    )
    loss.backward()

    assert net.mask_logits.grad is not None and float(net.mask_logits.grad.abs().sum()) > 0.0
    assert net.log_lambda_r.grad is not None and float(net.log_lambda_r.grad.abs().item()) > 0.0
    assert net.log_alpha_0.grad is not None and float(net.log_alpha_0.grad.abs().item()) > 0.0
    enc_grad_sum = sum(
        float(p.grad.abs().sum().item()) for p in net.encoder.parameters() if p.grad is not None
    )
    assert enc_grad_sum > 0.0
    if use_zone_gain:
        assert net.zone_gain_logits is not None and net.zone_gain_logits.grad is not None
        assert float(net.zone_gain_logits.grad.abs().sum().item()) > 0.0


def test_ridge_zero_mass_stability_and_all_modes_param_budget() -> None:
    # w -> 0 stability
    alpha_zero = closed_form_ridge_alpha(
        vis_masses=torch.zeros(4, 15, 3),
        vis_preds=torch.full((4, 15, 3), 10.0),
        valid_mask=torch.ones(4, 15),
        gamma=0.9,
        lambda_r=torch.tensor(0.5),
        alpha_0=torch.tensor(3.2),
        alpha_min=0.1,
        alpha_max=10.0,
    )
    assert torch.isfinite(alpha_zero).all()
    assert torch.allclose(alpha_zero, torch.full((4,), 3.2), atol=1e-6)

    # raw_pool + zero wifi -> masses stay eps, no NaN/Inf
    rp_net = SpilloverRidgeCalibNet(mode="pure_physics", encoder_type="raw_pool", init_alpha_0=2.5)
    assert sum(p.numel() for p in rp_net.encoder.parameters()) == 0
    out_zero = rp_net(torch.zeros(3, 5, 1, 140, 80), torch.full((3, 5, 3), 8.0))
    assert torch.isfinite(out_zero["preds"]).all()
    assert torch.isfinite(out_zero["alpha_t"]).all()

    # All modes forward/backward cleanly and stay well below 0.25M trainable params
    configs = [
        ("pure_physics", "cnn", True),
        ("bounded_residual", "cnn", True),
        ("ratecount_static", "cnn", True),
        ("pure_physics", "cnn", False),
        ("blackbox_mlp", "cnn", True),
        ("pure_physics", "raw_pool", True),
    ]
    torch.manual_seed(5)
    wifi = torch.rand(4, 6, 1, 140, 80)
    vis = torch.rand(4, 6, 3) * 12.0 + 1.0
    mask = torch.ones(4, 6)
    win_ts = torch.arange(6, dtype=torch.int64).unsqueeze(0).expand(4, 6) + 20
    tgt = torch.rand(4, 5) * 12.0 + 1.0

    for mode, enc, sink in configs:
        net = SpilloverRidgeCalibNet(
            mode=mode, encoder_type=enc, use_spillover_sink=sink, init_alpha_0=1.8
        )
        n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
        assert n_train < 250_000, f"Mode {(mode, enc, sink)} exceeded 0.25M params: {n_train}"

        out = net(wifi, vis, mask, win_ts)
        assert out["preds"].shape == (4, 5)
        assert out["masks"].shape == (6 if sink else 5, 35, 20)
        assert out["zone_masses"].shape == (4, 6 if sink else 5)
        assert torch.isfinite(out["preds"]).all()
        assert torch.isfinite(out["alpha_t"]).all()

        if mode == "ratecount_static":
            spread = float((out["alpha_t"].max() - out["alpha_t"].min()).item())
            assert spread == 0.0
            assert float(torch.max(torch.abs(out["alpha_t"] - 1.8)).item()) < 1e-6

        loss = torch.nn.functional.l1_loss(out["preds"], tgt) + torch.nn.functional.l1_loss(
            out["vis_wifi_preds"], tgt[:, net.seen_indices]
        )
        loss.backward()

    # Check bounded_residual stays strictly within [1 - delta_max, 1 + delta_max]
    br_net = SpilloverRidgeCalibNet(mode="bounded_residual", delta_max=0.25)
    pp_net = SpilloverRidgeCalibNet(mode="pure_physics")
    pp_net.load_state_dict(
        {k: v for k, v in br_net.state_dict().items() if k in pp_net.state_dict()}
    )
    with torch.no_grad():
        for mlp in br_net.residual_mlps:
            mlp[-1].weight.fill_(100.0)
            mlp[-1].bias.fill_(100.0)
        out_br = br_net(wifi, vis, mask, win_ts)
        out_pp = pp_net(wifi, vis, mask, win_ts)
    ratio = out_br["preds"][:, br_net.unseen_indices] / out_pp["preds"][:, pp_net.unseen_indices].clamp_min(1e-8)
    assert torch.all(ratio <= 1.25 + 1e-5) and torch.all(ratio >= 0.75 - 1e-5)

    # Check alpha_smooth_loss is permutation-invariant across batch rows
    s_net = SpilloverRidgeCalibNet(mode="pure_physics")
    perm = torch.tensor([3, 1, 0, 2])
    o1 = s_net(wifi, vis, mask, win_ts)
    o2 = s_net(wifi[perm], vis[perm], mask[perm], win_ts[perm])
    assert float(torch.abs(o1["alpha_smooth_loss"] - o2["alpha_smooth_loss"]).item()) < 1e-6


# ---------------------------------------------------------------------------
# 5. Lightning 2.6 weights_only=True, resume, E2E eval, R1 AP-dropout & CLI guards
# ---------------------------------------------------------------------------
def test_lightning_weights_only_resume_and_e2e_eval_export(tmp_path: Path) -> None:
    data_dir, video_ckpts = _write_synthetic_adca_env(tmp_path)

    # Use real OmegaConf ListConfig to verify recursive sanitization for weights_only=True
    omega_cfg = OmegaConf.create(
        {
            "video_list": [3, 5, 4, 2, 1],
            "video_ckpts": video_ckpts,
            "milestones": [1],
        }
    )
    assert isinstance(omega_cfg.video_list, ListConfig)
    assert isinstance(omega_cfg.milestones, ListConfig)

    dm = CausalCalibDataModule(
        data_dir=str(data_dir),
        wifi_file="des_maps_wifi_fz15_sigma2_bs1.mat",
        split_protocol="contiguous_guard",
        window_len=5,
        pad_mode="truncate_mask",
        video_list=omega_cfg.video_list,
        video_ckpts=omega_cfg.video_ckpts,
        vis_extract_device="auto",
        vis_extract_batch_size=256,
        batch_size=256,
        num_workers=0,
        shuffle_train=True,
    )

    def _build_lit(mode: str = "pure_physics", use_sink: bool = True) -> RidgeCalibLitModule:
        net = SpilloverRidgeCalibNet(
            mode=mode,
            encoder_type="cnn",
            use_spillover_sink=use_sink,
            use_zone_gain=True,
            fusion_video_scheme=3,
            video_list=omega_cfg.video_list,
        )
        sched_partial = partial(
            SequentialLR,
            schedulers=[
                partial(LinearLR, start_factor=0.2, end_factor=1.0, total_iters=1),
                partial(CosineAnnealingLR, T_max=5, eta_min=1e-4),
            ],
            milestones=omega_cfg.milestones,
        )
        return RidgeCalibLitModule(
            net=net,
            optimizer=partial(torch.optim.AdamW, lr=5e-3, weight_decay=1e-4),
            scheduler=sched_partial,
            split_protocol="contiguous_guard",
            window_len=5,
            pad_mode="truncate_mask",
        )

    ckpt_dir = tmp_path / "ckpts_pp"
    cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best",
        monitor="val/blind_d_mae",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_train_batches=2,
        limit_val_batches=1,
        limit_test_batches=1,
        callbacks=[cb],
    )
    lit = _build_lit(mode="pure_physics", use_sink=True)
    trainer.fit(model=lit, datamodule=dm)

    best_path = Path(cb.best_model_path)
    last_path = ckpt_dir / "last.ckpt"
    assert best_path.exists()
    assert last_path.exists()

    # Strict PyTorch/Lightning 2.6 weights_only=True load check
    best_raw = torch.load(best_path, map_location="cpu", weights_only=True)
    last_raw = torch.load(last_path, map_location="cpu", weights_only=True)
    assert not OmegaConf.is_config(best_raw.get("hyper_parameters"))
    assert not OmegaConf.is_config(last_raw.get("hyper_parameters"))
    assert isinstance(best_raw["hyper_parameters"]["video_list"], list)
    assert isinstance(last_raw["datamodule_hyper_parameters"]["video_list"], list)

    # test(ckpt_path="best")
    trainer.test(model=lit, datamodule=dm, ckpt_path="best")

    # Preserve epoch-1 best.ckpt before resuming (Lightning's save_top_k=1 may prune it)
    best_eval_path = tmp_path / "best_ep1_copy.ckpt"
    shutil.copy2(best_path, best_eval_path)

    # fit(ckpt_path="last") resume to epoch 2
    cb2 = ModelCheckpoint(
        dirpath=str(tmp_path / "ckpts_pp_resume"),
        filename="best_resumed",
        monitor="val/blind_d_mae",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    trainer2 = L.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_train_batches=2,
        limit_val_batches=1,
        callbacks=[cb2],
    )
    trainer2.fit(model=_build_lit(), datamodule=dm, ckpt_path=str(last_path))
    assert trainer2.current_epoch == 2

    # Save vis_preds cache once to make CLI eval checks fast
    vis_cache = tmp_path / "vis_preds.npy"
    np.save(vis_cache, dm.vis_preds_all)

    # CLI eval on bs1.mat + .npz export
    out_json = tmp_path / "eval_bs1.json"
    out_npz = tmp_path / "eval_bs1.npz"
    video_ckpts_posix = [f"'{Path(p).as_posix()}'" for p in video_ckpts]
    common_overrides = [
        f"data.data_dir='{data_dir.as_posix()}'",
        "data.window_len=5",
        f"data.vis_preds_cache_path='{vis_cache.as_posix()}'",
        f"data.video_ckpts=[{','.join(video_ckpts_posix)}]",
    ]
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval_r3_ridge_calib.py"),
            "--ckpt",
            str(best_eval_path),
            "--experiment",
            "proto_b_r3_pure_physics",
            "--split",
            "test",
            "--device",
            "cpu",
            "--output-json",
            str(out_json),
            "--save-preds-npz",
            str(out_npz),
            "--expected-split-protocol",
            "contiguous_guard",
            "--expected-window-len",
            "5",
            "--expected-use-spillover-sink",
            "true",
            "--expected-video-list",
            "3",
            "5",
            "4",
            "2",
            "1",
            *sum([["-o", ov] for ov in common_overrides], []),
        ],
        cwd=str(ROOT),
        check=True,
    )
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["split_protocol"] == "contiguous_guard"
    assert report["window_len"] == 5
    assert report["use_spillover_sink"] is True
    assert report["num_samples"] == 532
    assert report["spillover_energy_fraction"] is not None
    assert 0.0 <= report["spillover_energy_fraction"] <= 1.0
    m = report["metrics"]
    for key in ("sum_mae", "total_mae", "blind_u_mae", "blind_d_mae", "cancel_pct", "s1_mae", "s5_mae"):
        assert key in m and np.isfinite(m[key])
    assert "corr_pearson" in report["alpha_tracking"]
    assert "corr_spearman" in report["alpha_tracking"]

    with np.load(out_npz) as npz:
        assert npz["preds"].shape == (532, 5)
        assert npz["targets"].shape == (532, 5)
        assert npz["alpha_t"].shape == (532,)
        assert npz["zone_masses"].shape == (532, 6)
        assert npz["masks"].shape == (6, 35, 20)
        assert npz["timestamps"].shape == (532,)
        assert np.allclose(npz["masks"].sum(axis=0), 1.0, atol=1e-6)
        assert np.isfinite(npz["preds"]).all()
        assert np.isfinite(npz["alpha_t"]).all()

    # CLI eval on R1_desmaps_raps directory (rap4, rap6, rap10) via evaluator entry point
    from scripts.eval_r3_ridge_calib import build_parser, evaluate_r3_checkpoint

    r1_json = tmp_path / "eval_r1.json"
    r1_npz_base = tmp_path / "r1_exports"
    r1_args = build_parser().parse_args(
        [
            "--ckpt",
            str(best_eval_path),
            "--experiment",
            "proto_b_r3_pure_physics",
            "--split",
            "test",
            "--device",
            "cpu",
            "--r1-wifi-dir",
            str(data_dir / "R1_desmaps_raps"),
            "--output-json",
            str(r1_json),
            "--save-preds-npz",
            str(r1_npz_base),
            *sum([["-o", ov] for ov in common_overrides], []),
        ]
    )
    r1_rep = evaluate_r3_checkpoint(r1_args)
    r1_json.write_text(json.dumps(r1_rep, indent=2, allow_nan=False), encoding="utf-8")
    assert sorted(r1_rep["r1_ap_dropout_results"].keys()) == [
        "des_maps_rap10.mat",
        "des_maps_rap4.mat",
        "des_maps_rap6.mat",
    ]
    for rap_name in ("des_maps_rap4", "des_maps_rap6", "des_maps_rap10"):
        assert (r1_npz_base / f"{rap_name}.npz").exists()

    # Contract mismatch MUST raise ValueError (wrong window_len / wrong use_spillover_sink)
    for bad_flag in (["--expected-window-len", "15"], ["--expected-use-spillover-sink", "false"]):
        bad_args = build_parser().parse_args(
            [
                "--ckpt",
                str(best_eval_path),
                "--experiment",
                "proto_b_r3_pure_physics",
                "--split",
                "test",
                "--device",
                "cpu",
                "--output-json",
                str(tmp_path / "bad.json"),
                *bad_flag,
                *sum([["-o", ov] for ov in common_overrides], []),
            ]
        )
        with pytest.raises(ValueError, match="(?i)contract mismatch"):
            evaluate_r3_checkpoint(bad_args)

    # Verify ratecount_static JSON handles constant alpha_t safely (null correlations)
    rc_ckpt_dir = tmp_path / "ckpts_rc"
    rc_cb = ModelCheckpoint(
        dirpath=str(rc_ckpt_dir),
        filename="best",
        monitor="val/blind_d_mae",
        mode="min",
        save_top_k=1,
    )
    rc_trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_train_batches=1,
        limit_val_batches=1,
        callbacks=[rc_cb],
    )
    rc_trainer.fit(model=_build_lit(mode="ratecount_static", use_sink=True), datamodule=dm)
    rc_json = tmp_path / "eval_rc.json"
    rc_args = build_parser().parse_args(
        [
            "--ckpt",
            str(rc_cb.best_model_path),
            "--experiment",
            "proto_b_r3_ratecount_static",
            "--split",
            "test",
            "--device",
            "cpu",
            "--output-json",
            str(rc_json),
            *sum([["-o", ov] for ov in common_overrides], []),
        ]
    )
    rc_rep = evaluate_r3_checkpoint(rc_args)
    rc_json.write_text(json.dumps(rc_rep, indent=2, allow_nan=False), encoding="utf-8")
    assert rc_rep["alpha_tracking"]["is_constant"] is True
    assert rc_rep["alpha_tracking"]["corr_pearson"] is None
    assert rc_rep["alpha_tracking"]["corr_spearman"] is None

    # Verify no_sink JSON & .npz shapes (5 channels)
    ns_ckpt_dir = tmp_path / "ckpts_ns"
    ns_cb = ModelCheckpoint(
        dirpath=str(ns_ckpt_dir),
        filename="best",
        monitor="val/blind_d_mae",
        mode="min",
        save_top_k=1,
    )
    ns_trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_train_batches=1,
        limit_val_batches=1,
        callbacks=[ns_cb],
    )
    ns_trainer.fit(model=_build_lit(mode="pure_physics", use_sink=False), datamodule=dm)
    ns_json = tmp_path / "eval_ns.json"
    ns_npz = tmp_path / "eval_ns.npz"
    ns_args = build_parser().parse_args(
        [
            "--ckpt",
            str(ns_cb.best_model_path),
            "--experiment",
            "proto_b_r3_no_sink",
            "--split",
            "test",
            "--device",
            "cpu",
            "--output-json",
            str(ns_json),
            "--save-preds-npz",
            str(ns_npz),
            *sum([["-o", ov] for ov in common_overrides], []),
        ]
    )
    ns_rep = evaluate_r3_checkpoint(ns_args)
    ns_json.write_text(json.dumps(ns_rep, indent=2, allow_nan=False), encoding="utf-8")
    assert ns_rep["use_spillover_sink"] is False
    assert ns_rep["spillover_energy_fraction"] is None
    with np.load(ns_npz) as npz:
        assert npz["zone_masses"].shape == (532, 5)
        assert npz["masks"].shape == (5, 35, 20)


# ---------------------------------------------------------------------------
# 6. Static guards & Hydra composition of all 5 experiment configs
# ---------------------------------------------------------------------------
def test_static_guards_and_hydra_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(ROOT))
    forbidden_imports = {"cv2", "sklearn"}
    forbidden_substrings = ("/root/autodl-tmp", "C:\\Users\\", "C:/Users/")

    for py_path in NEW_PY_FILES:
        src = py_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_imports, (
                        f"Forbidden import '{alias.name}' in {py_path}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports, (
                    f"Forbidden import-from '{node.module}' in {py_path}"
                )
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "seed"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                ):
                    raise AssertionError(f"Forbidden torch.seed() call in {py_path}")
        if py_path.name != "test_r3_ridge_calib.py":
            for bad in forbidden_substrings:
                assert bad not in src, f"Hardcoded local path '{bad}' in {py_path}"

    config_dir = str(ROOT / "configs")
    expected_modes = {
        "proto_b_r3_pure_physics": ("pure_physics", True),
        "proto_b_r3_bounded_residual": ("bounded_residual", True),
        "proto_b_r3_ratecount_static": ("ratecount_static", True),
        "proto_b_r3_no_sink": ("pure_physics", False),
        "proto_b_r3_blackbox_mlp": ("blackbox_mlp", True),
    }
    for exp_name in EXPERIMENT_CONFIGS:
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(
                config_name="train.yaml",
                overrides=[
                    f"experiment={exp_name}",
                    "data.wifi_file=des_maps_wifi_fz15_sigma2_bs1_sw60.mat",
                    "data.window_len=30",
                    "data.video_ckpts=[v1.pth,v2.pth,v3.pth,v4.pth,v5.pth]",
                ],
            )
        exp_mode, exp_sink = expected_modes[exp_name]
        assert cfg.model.net.mode == exp_mode
        assert bool(cfg.model.net.use_spillover_sink) is exp_sink
        assert cfg.data.wifi_file == "des_maps_wifi_fz15_sigma2_bs1_sw60.mat"
        assert int(cfg.data.window_len) == 30
        assert int(cfg.model.window_len) == 30
        assert cfg.data.split_protocol == "contiguous_guard"
        assert cfg.callbacks.wdm_visualizer is None
        assert cfg.callbacks.model_checkpoint.monitor == "val/blind_d_mae"

        dm = hydra.utils.instantiate(cfg.data)
        lit = hydra.utils.instantiate(cfg.model)
        assert isinstance(dm, CausalCalibDataModule)
        assert isinstance(lit, RidgeCalibLitModule)
        assert lit.net.mode == exp_mode
        assert bool(lit.net.use_spillover_sink) is exp_sink
        assert sum(p.numel() for p in lit.parameters() if p.requires_grad) < 250_000
