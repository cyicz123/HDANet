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

from scripts.eval_r3_ridge_calib import build_parser, evaluate_r3_checkpoint
from src.data.causal_calib_datamodule import (
    PRECISION_CONVENTION,
    CausalCalibDataModule,
    CausalCalibDataset,
    build_causal_window_pairs,
    extract_visible_camera_predictions,
    load_frozen_video_models,
    predict_frozen_camera_frames,
    resolve_and_validate_video_ckpts,
    save_vis_anchor_cache,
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

    perm = rng.permutation(TOTAL_TIMESTEPS).astype(np.int64)
    raw_train = np.sort(perm[:1140])
    raw_test = np.sort(perm[1140:])
    with h5py.File(data_dir / "trainidx15rand.mat", "w") as f:
        f.create_dataset("trainidx", data=raw_train.reshape(1, -1))
        f.create_dataset("testidx", data=raw_test.reshape(1, -1))
    trainidx, testidx = raw_test, raw_train

    t_grid = np.linspace(0.0, 4.0 * np.pi, TOTAL_TIMESTEPS, dtype=np.float32)
    counts = np.zeros((TOTAL_TIMESTEPS, 6), dtype=np.int64)
    for z in range(5):
        wave = 6.0 + 4.0 * np.sin(t_grid + 0.7 * z) + rng.integers(-1, 2, size=TOTAL_TIMESTEPS)
        counts[:, z] = np.clip(np.round(wave), 1, 25).astype(np.int64)
    counts[:, 5] = counts[:, :5].sum(axis=1)
    scio.savemat(data_dir / "gt_counts.mat", {"gt_counts": counts})

    wifi_bs1 = rng.uniform(0.05, 0.5, size=(TOTAL_TIMESTEPS, 140, 80)).astype(np.float32)
    scale = (1.0 + 0.5 * np.sin(t_grid)).astype(np.float32)[:, None, None]
    wifi_bs1 = wifi_bs1 * scale
    wifi_sw60 = np.clip(wifi_bs1 * 0.9 + 0.02, 0.0, None).astype(np.float32)
    _write_hdf5_wifi(data_dir / "des_maps_wifi_fz15_sigma2_bs1.mat", wifi_bs1)
    _write_hdf5_wifi(data_dir / "des_maps_wifi_fz15_sigma2_sw60.mat", wifi_sw60)

    for rap_k, mult in (("rap4", 0.4), ("rap6", 0.6), ("rap10", 1.0)):
        _write_hdf5_wifi(r1_dir / f"des_maps_{rap_k}.mat", wifi_bs1 * mult)

    for cam_id in cameras:
        vid_tr = rng.uniform(0.0, 1.0, size=(len(trainidx), 3, 80, 160)).astype(np.float32)
        vid_te = rng.uniform(0.0, 1.0, size=(len(testidx), 3, 80, 160)).astype(np.float32)
        torch.save(vid_tr, img_dir / f"crop_video{cam_id}_80x160_train.pt")
        torch.save(vid_te, img_dir / f"crop_video{cam_id}_80x160_test.pt")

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
# 1. Strict causal window pairs: ZERO cross-block & ZERO cross-split overlap (incl. prev window)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("window_len", [1, 5, 15, 30])
@pytest.mark.parametrize("pad_mode", ["truncate_mask", "repeat_first"])
def test_causal_windows_zero_cross_block_and_split_overlap(
    window_len: int, pad_mode: str
) -> None:
    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    guard_set = set(blocks_to_indices(PROTOCOL_B_GUARD_BLOCKS).tolist())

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

        (
            target_ts,
            win_ts,
            win_mask,
            prev_win_ts,
            prev_win_mask,
            has_prev_t,
        ) = build_causal_window_pairs(indices=indices, window_len=window_len, pad_mode=pad_mode)
        assert len(target_ts) == len(indices)
        assert win_ts.shape == (len(indices), window_len)
        assert prev_win_ts.shape == (len(indices), window_len)
        assert win_mask.shape == (len(indices), window_len)
        assert prev_win_mask.shape == (len(indices), window_len)
        assert has_prev_t.shape == (len(indices),)

        seen_raw = set()
        for i in range(len(target_ts)):
            t = int(target_ts[i])
            b_id, b_start, b_end = ts_to_block[t]
            row_ts = win_ts[i]
            row_m = win_mask[i]
            p_ts = prev_win_ts[i]
            p_m = prev_win_mask[i]

            assert bool(has_prev_t[i]) == (t > b_start)
            assert int(row_ts[-1]) == t
            assert float(row_m[-1]) == 1.0
            assert np.all(row_ts <= t)
            assert np.all(row_ts >= b_start) and np.all(row_ts <= b_end)

            # L+1 union consistency: [prev_ts[0], win_ts...] == [prev_ts..., t]
            assert np.array_equal(p_ts[1:], row_ts[:-1]) if window_len > 1 else True
            if has_prev_t[i]:
                assert int(p_ts[-1]) == t - 1
                assert np.all(p_ts <= t - 1)
                assert np.all(p_ts >= b_start) and np.all(p_ts <= b_end)
            else:
                assert np.all(p_ts == b_start)

            for tau in list(row_ts.tolist()) + list(p_ts.tolist()):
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
                if has_prev_t[i]:
                    p_real = min(window_len, (t - 1) - b_start + 1)
                    p_pad = window_len - p_real
                    if p_pad > 0:
                        assert np.all(p_m[:p_pad] == 0.0)
                        assert np.all(p_ts[:p_pad] == b_start)
                    assert np.all(p_m[p_pad:] == 1.0)
                else:
                    assert np.all(p_m == 0.0)
            else:
                assert np.all(row_m == 1.0)
                assert np.all(p_m == 1.0)

        split_raw_sets[split_name] = seen_raw

    assert len(split_raw_sets["train"] & split_raw_sets["val"]) == 0
    assert len(split_raw_sets["train"] & split_raw_sets["test"]) == 0
    assert len(split_raw_sets["val"] & split_raw_sets["test"]) == 0


# ---------------------------------------------------------------------------
# 2. [P0-1] Exact alpha_smooth_loss for full length-L previous window (incl. L=1 & Codex repro)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pad_mode", ["truncate_mask", "repeat_first"])
def test_alpha_smooth_exact_full_length_prev_window(pad_mode: str) -> None:
    # Exact Codex R1 repro: raw_pool, L=2, gamma=0.9, no zone_gain, w~1, anchors 10 -> 1 -> 1
    T = 5
    # With AvgPool2d(4) over 140x80 (=700 cells) and uniform 6-way softmax (1/6 each):
    # cell_val = 6 / 700 yields zone mass = 1.0 + eps (~1.000001)
    cell_val = 6.0 / (35.0 * 20.0)
    wifi = np.full((T, 1, 140, 80), cell_val, dtype=np.float32)
    vis = np.ones((T, 3), dtype=np.float32)
    vis[0, :] = 10.0
    vis[1, :] = 1.0
    vis[2, :] = 1.0
    labels = np.ones((T, 5), dtype=np.float32)

    ds2 = CausalCalibDataset(
        wifi_all=wifi,
        vis_preds_all=vis,
        labels_all=labels,
        indices=np.arange(T),
        window_len=2,
        pad_mode=pad_mode,
    )
    net = SpilloverRidgeCalibNet(
        mode="pure_physics",
        encoder_type="raw_pool",
        use_spillover_sink=True,
        use_zone_gain=False,
        gamma=0.9,
        init_lambda_r=1.0,
        init_alpha_0=1.0,
    )

    # Block start t=0 must skip smooth loss
    s0 = ds2[0]
    assert bool(s0["has_prev_t"].item()) is False
    out0 = net(
        wifi_window=s0["wifi_window"].unsqueeze(0),
        vis_preds_window=s0["vis_preds_window"].unsqueeze(0),
        window_valid_mask=s0["window_valid_mask"].unsqueeze(0),
        window_timestamps=s0["window_timestamps"].unsqueeze(0),
        prev_wifi_frame=s0["prev_wifi_frame"].unsqueeze(0),
        prev_vis_preds_frame=s0["prev_vis_preds_frame"].unsqueeze(0),
        prev_window_valid_mask=s0["prev_window_valid_mask"].unsqueeze(0),
        prev_window_timestamps=s0["prev_window_timestamps"].unsqueeze(0),
        has_prev_t=s0["has_prev_t"].unsqueeze(0),
    )
    assert float(out0["alpha_smooth_loss"].item()) == 0.0

    # t=2 compares full L=2 window [1,2] vs full L=2 window [0,1] -> ~3.62685895
    s2 = ds2[2]
    assert bool(s2["has_prev_t"].item()) is True
    assert s2["prev_window_timestamps"].tolist() == [0, 1]
    assert s2["window_timestamps"].tolist() == [1, 2]
    out2 = net(
        wifi_window=s2["wifi_window"].unsqueeze(0),
        vis_preds_window=s2["vis_preds_window"].unsqueeze(0),
        window_valid_mask=s2["window_valid_mask"].unsqueeze(0),
        window_timestamps=s2["window_timestamps"].unsqueeze(0),
        prev_wifi_frame=s2["prev_wifi_frame"].unsqueeze(0),
        prev_vis_preds_frame=s2["prev_vis_preds_frame"].unsqueeze(0),
        prev_window_valid_mask=s2["prev_window_valid_mask"].unsqueeze(0),
        prev_window_timestamps=s2["prev_window_timestamps"].unsqueeze(0),
        has_prev_t=s2["has_prev_t"].unsqueeze(0),
    )
    expected_diff = 3.62685895
    assert abs(float(out2["alpha_smooth_loss"].item()) - expected_diff) < 1e-4

    # L=1 must also compute exact |alpha_1(1) - alpha_1(0)| (NOT zero!)
    ds1 = CausalCalibDataset(
        wifi_all=wifi,
        vis_preds_all=vis,
        labels_all=labels,
        indices=np.arange(T),
        window_len=1,
        pad_mode=pad_mode,
    )
    b0 = ds1[0]
    b1 = ds1[1]
    assert bool(b0["has_prev_t"].item()) is False
    assert bool(b1["has_prev_t"].item()) is True
    out_l1_0 = net(
        wifi_window=b0["wifi_window"].unsqueeze(0),
        vis_preds_window=b0["vis_preds_window"].unsqueeze(0),
        window_valid_mask=b0["window_valid_mask"].unsqueeze(0),
        window_timestamps=b0["window_timestamps"].unsqueeze(0),
        prev_wifi_frame=b0["prev_wifi_frame"].unsqueeze(0),
        prev_vis_preds_frame=b0["prev_vis_preds_frame"].unsqueeze(0),
        prev_window_valid_mask=b0["prev_window_valid_mask"].unsqueeze(0),
        prev_window_timestamps=b0["prev_window_timestamps"].unsqueeze(0),
        has_prev_t=b0["has_prev_t"].unsqueeze(0),
    )
    assert float(out_l1_0["alpha_smooth_loss"].item()) == 0.0

    out_l1_1 = net(
        wifi_window=b1["wifi_window"].unsqueeze(0),
        vis_preds_window=b1["vis_preds_window"].unsqueeze(0),
        window_valid_mask=b1["window_valid_mask"].unsqueeze(0),
        window_timestamps=b1["window_timestamps"].unsqueeze(0),
        prev_wifi_frame=b1["prev_wifi_frame"].unsqueeze(0),
        prev_vis_preds_frame=b1["prev_vis_preds_frame"].unsqueeze(0),
        prev_window_valid_mask=b1["prev_window_valid_mask"].unsqueeze(0),
        prev_window_timestamps=b1["prev_window_timestamps"].unsqueeze(0),
        has_prev_t=b1["has_prev_t"].unsqueeze(0),
    )
    # alpha_1(0) = (3*10 + 1)/(3*1 + 1) = 7.75; alpha_1(1) = (3*1 + 1)/(3*1 + 1) = 1.0 -> diff = 6.75
    assert abs(float(out_l1_1["alpha_smooth_loss"].item()) - 6.75) < 1e-4


# ---------------------------------------------------------------------------
# 3. [P0-2 & P1-1] Canonical fp64_no_tf32_det parity across batch sizes + metadata cache fail-closed
# ---------------------------------------------------------------------------
def test_cached_vis_anchor_parity_and_batch_size_invariance(tmp_path: Path) -> None:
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

    # Check batch-size invariance and TF32/cuDNN flag restoration
    prev_matmul = getattr(torch.backends.cuda.matmul, "allow_tf32", None)
    prev_cudnn = getattr(torch.backends.cudnn, "allow_tf32", None)
    prev_det = getattr(torch.backends.cudnn, "deterministic", None)
    prev_bench = getattr(torch.backends.cudnn, "benchmark", None)

    devices_to_test = ["cpu"]
    if torch.cuda.is_available():
        devices_to_test.append("cuda")

    for dev in devices_to_test:
        preds_by_bs = {
            bs: predict_frozen_camera_frames(models[0], full_videos[0], batch_size=bs, device=dev)
            for bs in (1, 5, 10, 32, 64)
        }
        ref = preds_by_bs[1]
        for bs, arr in preds_by_bs.items():
            diff = float(np.max(np.abs(arr - ref)))
            assert diff < 1e-5, f"Batch-size drift on {dev} bs={bs}: {diff}"

    assert getattr(torch.backends.cuda.matmul, "allow_tf32", None) == prev_matmul
    assert getattr(torch.backends.cudnn, "allow_tf32", None) == prev_cudnn
    assert getattr(torch.backends.cudnn, "deterministic", None) == prev_det
    assert getattr(torch.backends.cudnn, "benchmark", None) == prev_bench

    cached = extract_visible_camera_predictions(
        full_videos_by_cam=full_videos,
        models=models,
        batch_size=8,
        device="cpu",
    )
    max_diff = verify_vis_anchor_parity(
        cached_vis_preds=cached,
        full_videos_by_cam=full_videos,
        models=models,
        timestamps=[0, 5, 13, 21, 31],
        device="cpu",
    )
    assert max_diff < 1e-5

    # Legacy Protocol A filename rejected under Protocol B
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


def _seed_verified_cache(
    dm: CausalCalibDataModule,
    data_dir: Path,
    cache_path: Path,
    anchors: np.ndarray,
) -> None:
    """Write a legitimate metadata-verified cache using the exact production metadata builder."""
    index_path = str(data_dir / dm.hparams.index_file)
    img_data_dir = str(data_dir / dm.hparams.img_dir)
    video_prefix = dm.hparams.video_save_names[int(dm.hparams.video_type_no) - 1]
    ckpt_meta = resolve_and_validate_video_ckpts(
        video_ckpts=dm.hparams.video_ckpts,
        visible_cameras=dm.visible_cameras,
        expected_split_protocol=dm.hparams.video_expected_split_protocol,
    )
    meta = dm._build_cache_metadata(
        index_path=index_path,
        img_data_dir=img_data_dir,
        video_prefix=video_prefix,
        resolved_ckpt_meta=ckpt_meta,
        expected_t=anchors.shape[0],
    )
    save_vis_anchor_cache(str(cache_path), anchors, meta)


@pytest.fixture(scope="module")
def synthetic_adca_env(tmp_path_factory: pytest.TempPathFactory) -> Tuple[Path, List[str]]:
    base_dir = tmp_path_factory.mktemp("r3_synth_adca")
    return _write_synthetic_adca_env(base_dir, cameras=(1, 3, 4, 5))


def test_vis_anchor_cache_fail_closed_provenance(
    tmp_path: Path, synthetic_adca_env: Tuple[Path, List[str]]
) -> None:
    data_dir, video_ckpts_b = synthetic_adca_env
    cache_npz = tmp_path / "vis_cache.npz"
    rng = np.random.default_rng(19)
    dummy_anchors = rng.uniform(1.0, 10.0, size=(TOTAL_TIMESTEPS, 3)).astype(np.float32)

    # Populate valid Protocol B cache for video_list=[3,5,4,2,1]
    dm_b = CausalCalibDataModule(
        data_dir=str(data_dir),
        wifi_file="des_maps_wifi_fz15_sigma2_bs1.mat",
        split_protocol="contiguous_guard",
        video_list=[3, 5, 4, 2, 1],
        video_ckpts=video_ckpts_b,
        video_expected_split_protocol="contiguous_guard",
        vis_preds_cache_path=str(cache_npz),
        vis_extract_device="auto",
        vis_extract_batch_size=64,
    )
    _seed_verified_cache(dm_b, data_dir, cache_npz, dummy_anchors)
    dm_b.setup()
    assert cache_npz.exists()
    assert np.allclose(dm_b.vis_preds_all, dummy_anchors)

    # Check metadata includes precision_convention
    with np.load(cache_npz, allow_pickle=False) as npz:
        meta = json.loads(bytes(npz["meta_json"].tolist()).decode("utf-8"))
        assert meta["precision_convention"] == PRECISION_CONVENTION
        assert meta["visible_cameras"] == [3, 5, 4]

    # 1. Reordered cameras [5,3,4,2,1] MUST be rejected
    dm_reorder = CausalCalibDataModule(
        data_dir=str(data_dir),
        wifi_file="des_maps_wifi_fz15_sigma2_bs1.mat",
        split_protocol="contiguous_guard",
        video_list=[5, 3, 4, 2, 1],
        video_ckpts=video_ckpts_b,
        video_expected_split_protocol="contiguous_guard",
        vis_preds_cache_path=str(cache_npz),
        vis_extract_device="auto",
    )
    with pytest.raises(ValueError, match="visible_cameras"):
        dm_reorder.setup()

    # 2. Swapped camera [3,5,1,2,4] MUST be rejected
    dm_swap = CausalCalibDataModule(
        data_dir=str(data_dir),
        wifi_file="des_maps_wifi_fz15_sigma2_bs1.mat",
        split_protocol="contiguous_guard",
        video_list=[3, 5, 1, 2, 4],
        video_ckpts=video_ckpts_b,
        video_expected_split_protocol="contiguous_guard",
        vis_preds_cache_path=str(cache_npz),
        vis_extract_device="auto",
    )
    with pytest.raises(ValueError, match="visible_cameras"):
        dm_swap.setup()

    # 3. Bare .npy cache lacking metadata MUST be rejected
    bare_npy = tmp_path / "bare_legacy.npy"
    np.save(bare_npy, dm_b.vis_preds_all)
    dm_bare = CausalCalibDataModule(
        data_dir=str(data_dir),
        wifi_file="des_maps_wifi_fz15_sigma2_bs1.mat",
        split_protocol="contiguous_guard",
        video_list=[3, 5, 4, 2, 1],
        video_ckpts=video_ckpts_b,
        video_expected_split_protocol="contiguous_guard",
        vis_preds_cache_path=str(bare_npy),
        vis_extract_device="auto",
    )
    with pytest.raises(ValueError, match="metadata|bare"):
        dm_bare.setup()

    # 4. Valid Protocol A (legacy_swap) cache MUST be rejected when switched to Protocol B
    proto_a_dir = tmp_path / "proto_a_ckpts"
    proto_a_dir.mkdir()
    proto_a_ckpts: List[str] = []
    for cam_id in (3, 4, 5):
        m = DetectionResNet34(output_size=1, use_attention=True)
        p = proto_a_dir / f"video_resnet_v{cam_id}_proto_a.pth"
        torch.save({"model": m.state_dict(), "split_protocol": "legacy_swap"}, p)
        proto_a_ckpts.append(str(p))

    cache_a = tmp_path / "vis_cache_proto_a.npz"
    dm_a = CausalCalibDataModule(
        data_dir=str(data_dir),
        wifi_file="des_maps_wifi_fz15_sigma2_bs1.mat",
        split_protocol="legacy_swap",
        video_list=[3, 5, 4, 2, 1],
        video_ckpts=proto_a_ckpts,
        video_expected_split_protocol="legacy_swap",
        vis_preds_cache_path=str(cache_a),
        vis_extract_device="auto",
    )
    _seed_verified_cache(dm_a, data_dir, cache_a, dummy_anchors)
    dm_a.setup()
    assert cache_a.exists()

    # Using Protocol A cache with Protocol B weights -> rejected by metadata mismatch
    dm_a_to_b = CausalCalibDataModule(
        data_dir=str(data_dir),
        wifi_file="des_maps_wifi_fz15_sigma2_bs1.mat",
        split_protocol="contiguous_guard",
        video_list=[3, 5, 4, 2, 1],
        video_ckpts=video_ckpts_b,
        video_expected_split_protocol="contiguous_guard",
        vis_preds_cache_path=str(cache_a),
        vis_extract_device="auto",
    )
    with pytest.raises(ValueError, match="split_protocol"):
        dm_a_to_b.setup()

    # Using Protocol A cache with Protocol A weights under Protocol B -> rejected by ckpt guard
    dm_a_weights_b = CausalCalibDataModule(
        data_dir=str(data_dir),
        wifi_file="des_maps_wifi_fz15_sigma2_bs1.mat",
        split_protocol="contiguous_guard",
        video_list=[3, 5, 4, 2, 1],
        video_ckpts=proto_a_ckpts,
        video_expected_split_protocol="contiguous_guard",
        vis_preds_cache_path=str(cache_a),
        vis_extract_device="auto",
    )
    with pytest.raises(RuntimeError, match="Split protocol mismatch"):
        dm_a_weights_b.setup()


# ---------------------------------------------------------------------------
# 4. Simplex masks, ridge parity vs NumPy, zero dead params, equal-param budget & visible_residual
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
    assert max_err < 1e-6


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
    assert float(torch.max(torch.abs(out["preds"][:, net.seen_indices] - vis_win[:, -1, :])).detach().item()) == 0.0

    target = torch.from_numpy(rng.uniform(1.0, 15.0, size=(B, 5)).astype(np.float32))
    loss = (
        torch.nn.functional.l1_loss(out["vis_wifi_preds"], target[:, net.seen_indices])
        + torch.nn.functional.l1_loss(out["preds"][:, net.unseen_indices], target[:, net.unseen_indices])
    )
    loss.backward()

    assert net.mask_logits.grad is not None and float(net.mask_logits.grad.abs().sum()) > 0.0
    assert net.log_lambda_r is not None and net.log_lambda_r.grad is not None and float(net.log_lambda_r.grad.abs().item()) > 0.0
    assert net.log_alpha_0 is not None and net.log_alpha_0.grad is not None and float(net.log_alpha_0.grad.abs().item()) > 0.0
    assert sum(float(p.grad.abs().sum().item()) for p in net.encoder.parameters() if p.grad is not None) > 0.0
    if use_zone_gain:
        assert net.zone_gain_logits is not None and net.zone_gain_logits.grad is not None
        assert float(net.zone_gain_logits.grad.abs().sum().item()) > 0.0


def test_equal_param_budget_zero_dead_params_and_visible_residual() -> None:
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

    # raw_pool + zero wifi -> zero encoder params, no NaN/Inf
    rp_net = SpilloverRidgeCalibNet(mode="pure_physics", encoder_type="raw_pool", init_alpha_0=2.5)
    assert sum(p.numel() for p in rp_net.encoder.parameters()) == 0
    out_zero = rp_net(torch.zeros(3, 5, 1, 140, 80), torch.full((3, 5, 3), 8.0))
    assert torch.isfinite(out_zero["preds"]).all() and torch.isfinite(out_zero["alpha_t"]).all()

    torch.manual_seed(5)
    wifi = torch.rand(4, 6, 1, 140, 80)
    vis = torch.rand(4, 6, 3) * 12.0 + 1.0
    mask = torch.ones(4, 6)
    win_ts = torch.arange(6, dtype=torch.int64).unsqueeze(0).expand(4, 6) + 20
    tgt = torch.rand(4, 5) * 12.0 + 1.0

    # [P1-3] Verify exact active parameter counts & ZERO dead params across all 4 modes
    counts: Dict[str, int] = {}
    for mode in ("pure_physics", "ratecount_static", "bounded_residual", "blackbox_mlp"):
        net = SpilloverRidgeCalibNet(mode=mode, encoder_type="cnn", use_spillover_sink=True, init_alpha_0=1.8)
        n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
        counts[mode] = n_train
        assert n_train < 250_000

        if mode == "ratecount_static":
            assert net.log_lambda_r is None
        if mode == "blackbox_mlp":
            assert net.log_lambda_r is None and net.log_alpha_0 is None and net.zone_gain_logits is None

        opt = torch.optim.SGD(net.parameters(), lr=1e-2)
        for step_idx in range(2 if mode == "bounded_residual" else 1):
            opt.zero_grad()
            out = net(wifi, vis, mask, win_ts)
            if mode == "ratecount_static":
                assert float((out["alpha_t"].max() - out["alpha_t"].min()).item()) == 0.0
                assert float(torch.max(torch.abs(out["alpha_t"] - 1.8)).item()) < 1e-6
            loss = torch.nn.functional.l1_loss(
                out["preds"][:, net.unseen_indices], tgt[:, net.unseen_indices]
            ) + torch.nn.functional.l1_loss(
                out["vis_wifi_preds"], tgt[:, net.seen_indices]
            )
            loss.backward()
            if step_idx == 0 and mode == "bounded_residual":
                opt.step()

        dead = [
            name
            for name, p in net.named_parameters()
            if p.requires_grad and (p.grad is None or float(p.grad.abs().sum().item()) == 0.0)
        ]
        assert dead == [], f"Dead trainable parameter(s) found in mode={mode}: {dead}"

    # Tight equal-parameter budget assertions
    assert counts["pure_physics"] == 7024
    assert counts["ratecount_static"] == 7023
    assert counts["bounded_residual"] == 7330
    assert counts["blackbox_mlp"] == 7308
    assert abs(counts["blackbox_mlp"] - counts["bounded_residual"]) / counts["bounded_residual"] <= 0.02
    assert abs(counts["blackbox_mlp"] - counts["pure_physics"]) / counts["pure_physics"] < 0.05
    assert abs(counts["bounded_residual"] - counts["pure_physics"]) / counts["pure_physics"] < 0.05

    # [P1-4] visible_residual=True gets non-zero gradients and respects visible_res_max
    vr_net = SpilloverRidgeCalibNet(mode="pure_physics", visible_residual=True, visible_res_max=0.5)
    vr_lit = RidgeCalibLitModule(net=vr_net)
    batch = {
        "wifi_window": wifi,
        "vis_preds_window": vis,
        "window_valid_mask": mask,
        "window_timestamps": win_ts,
        "target": vis[:, -1, :].mean(dim=1, keepdim=True).expand(4, 5) + 9.5,
    }
    loss_vr, parts_vr, out_vr, _ = vr_lit.model_step(batch)
    assert float(parts_vr["vis_pred_l1"].item()) > 0.0
    loss_vr.backward()
    assert vr_net.vis_res_head is not None
    assert float(vr_net.vis_res_head.weight.grad.abs().sum().item()) > 0.0
    assert float(vr_net.vis_res_head.bias.grad.abs().sum().item()) > 0.0

    with torch.no_grad():
        vr_net.vis_res_head.weight.fill_(50.0)
        vr_net.vis_res_head.bias.fill_(50.0)
        out_bound = vr_net(wifi, vis, mask, win_ts)
    delta_vis = (out_bound["preds"][:, vr_net.seen_indices] - vis[:, -1, :]).abs()
    assert torch.all(delta_vis <= 0.5 + 1e-6)


# ---------------------------------------------------------------------------
# 5. [P1-2 & P1-5] Lightning 2.6 weights_only=True, resume, contract guards & relative CLI paths
# ---------------------------------------------------------------------------
def test_lightning_weights_only_resume_and_e2e_eval_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_adca_env: Tuple[Path, List[str]],
) -> None:
    data_dir, video_ckpts_all = synthetic_adca_env
    video_ckpts = [p for p in video_ckpts_all if "_v1_" not in p]

    omega_cfg = OmegaConf.create(
        {
            "video_list": [3, 5, 4, 2, 1],
            "video_ckpts": video_ckpts,
            "milestones": [1],
        }
    )
    assert isinstance(omega_cfg.video_list, ListConfig)
    assert isinstance(omega_cfg.milestones, ListConfig)

    vis_cache = tmp_path / "vis_preds.npz"
    dm = CausalCalibDataModule(
        data_dir=str(data_dir),
        wifi_file="des_maps_wifi_fz15_sigma2_bs1.mat",
        split_protocol="contiguous_guard",
        window_len=5,
        pad_mode="truncate_mask",
        video_list=omega_cfg.video_list,
        video_ckpts=omega_cfg.video_ckpts,
        vis_preds_cache_path=str(vis_cache),
        vis_extract_device="auto",
        vis_extract_batch_size=256,
        batch_size=256,
        num_workers=0,
        shuffle_train=True,
    )
    rng = np.random.default_rng(2027)
    t_wave = np.linspace(0.0, 4.0 * np.pi, TOTAL_TIMESTEPS, dtype=np.float32)
    synth_anchors = np.stack(
        [6.0 + 3.0 * np.sin(t_wave + 0.5 * k) + rng.normal(0.0, 0.2, TOTAL_TIMESTEPS) for k in range(3)],
        axis=1,
    ).astype(np.float32)
    _seed_verified_cache(dm, data_dir, vis_cache, synth_anchors)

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
    assert best_path.exists() and last_path.exists() and vis_cache.exists()

    best_raw = torch.load(best_path, map_location="cpu", weights_only=True)
    last_raw = torch.load(last_path, map_location="cpu", weights_only=True)
    assert "r3_eval_contract" in best_raw
    assert best_raw["r3_eval_contract"]["pad_mode"] == "truncate_mask"
    assert best_raw["r3_eval_contract"]["gamma"] == pytest.approx(0.9)
    assert best_raw["r3_eval_contract"]["mask_temp"] == pytest.approx(1.0)
    assert not OmegaConf.is_config(best_raw.get("hyper_parameters"))
    assert not OmegaConf.is_config(last_raw.get("hyper_parameters"))
    assert isinstance(best_raw["hyper_parameters"]["video_list"], list)
    assert isinstance(last_raw["datamodule_hyper_parameters"]["video_list"], list)

    trainer.test(model=lit, datamodule=dm, ckpt_path="best")
    best_eval_path = tmp_path / "best_ep1_copy.ckpt"
    shutil.copy2(best_path, best_eval_path)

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

    # One real CLI subprocess invocation on bs1.mat + .npz export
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
    assert report["num_samples"] == 532
    assert report["spillover_energy_fraction"] is not None
    with np.load(out_npz) as npz:
        assert npz["preds"].shape == (532, 5)
        assert npz["targets"].shape == (532, 5)
        assert npz["alpha_t"].shape == (532,)
        assert npz["zone_masses"].shape == (532, 6)
        assert npz["masks"].shape == (6, 35, 20)
        assert npz["timestamps"].shape == (532,)
        assert np.allclose(npz["masks"].sum(axis=0), 1.0, atol=1e-6)

    # Legal wifi_file swap (sw60.mat) passes contract check cleanly
    sw_args = build_parser().parse_args(
        [
            "--ckpt",
            str(best_eval_path),
            "--experiment",
            "proto_b_r3_pure_physics",
            "--split",
            "test",
            "--device",
            "cpu",
            "--wifi-file",
            "des_maps_wifi_fz15_sigma2_sw60.mat",
            "--output-json",
            str(tmp_path / "eval_sw60.json"),
            *sum([["-o", ov] for ov in common_overrides], []),
        ]
    )
    sw_rep = evaluate_r3_checkpoint(sw_args)
    assert sw_rep["num_samples"] == 532

    # [P1-5] Relative --r1-wifi-dir and directory-prefixed relative --wifi-file resolve against CWD
    monkeypatch.chdir(data_dir.parent)
    rel_wf_args = build_parser().parse_args(
        [
            "--ckpt",
            str(best_eval_path),
            "--experiment",
            "proto_b_r3_pure_physics",
            "--split",
            "test",
            "--device",
            "cpu",
            "--wifi-file",
            "adca/des_maps_wifi_fz15_sigma2_sw60.mat",
            "--output-json",
            str(tmp_path / "eval_rel_wf.json"),
            *sum([["-o", ov] for ov in common_overrides], []),
        ]
    )
    rel_wf_rep = evaluate_r3_checkpoint(rel_wf_args)
    assert rel_wf_rep["num_samples"] == 532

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
            "adca/R1_desmaps_raps",
            "--output-json",
            str(r1_json),
            "--save-preds-npz",
            str(r1_npz_base),
            *sum([["-o", ov] for ov in common_overrides], []),
        ]
    )
    r1_rep = evaluate_r3_checkpoint(r1_args)
    assert sorted(r1_rep["r1_ap_dropout_results"].keys()) == [
        "des_maps_rap10.mat",
        "des_maps_rap4.mat",
        "des_maps_rap6.mat",
    ]
    for rap_name in ("des_maps_rap4", "des_maps_rap6", "des_maps_rap10"):
        assert (r1_npz_base / f"{rap_name}.npz").exists()

    # [P1-2] Mismatched inference-affecting hyperparameters MUST fail closed
    for bad_override in (
        "data.pad_mode=repeat_first",
        "model.net.gamma=0.1",
        "model.net.mask_temp=0.1",
        "model.net.alpha_min=0.5",
        "model.net.delta_max=0.5",
        "model.net.visible_residual=true",
    ):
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
                "-o",
                bad_override,
                *sum([["-o", ov] for ov in common_overrides], []),
            ]
        )
        with pytest.raises(ValueError, match="(?i)contract mismatch"):
            evaluate_r3_checkpoint(bad_args)

    # CLI flag mismatch guards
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
                str(tmp_path / "bad_flag.json"),
                *bad_flag,
                *sum([["-o", ov] for ov in common_overrides], []),
            ]
        )
        with pytest.raises(ValueError, match="(?i)contract mismatch"):
            evaluate_r3_checkpoint(bad_args)

    # Verify ratecount_static JSON handles constant alpha_t safely (null correlations)
    rc_cb = ModelCheckpoint(
        dirpath=str(tmp_path / "ckpts_rc"),
        filename="best",
        monitor="val/blind_d_mae",
        mode="min",
        save_top_k=1,
    )
    L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_train_batches=1,
        limit_val_batches=1,
        callbacks=[rc_cb],
    ).fit(model=_build_lit(mode="ratecount_static", use_sink=True), datamodule=dm)
    rc_rep = evaluate_r3_checkpoint(
        build_parser().parse_args(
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
                str(tmp_path / "eval_rc.json"),
                *sum([["-o", ov] for ov in common_overrides], []),
            ]
        )
    )
    assert rc_rep["alpha_tracking"]["is_constant"] is True
    assert rc_rep["alpha_tracking"]["corr_pearson"] is None
    assert rc_rep["alpha_tracking"]["corr_spearman"] is None

    # Verify no_sink JSON & .npz shapes (5 channels)
    ns_cb = ModelCheckpoint(
        dirpath=str(tmp_path / "ckpts_ns"),
        filename="best",
        monitor="val/blind_d_mae",
        mode="min",
        save_top_k=1,
    )
    L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_train_batches=1,
        limit_val_batches=1,
        callbacks=[ns_cb],
    ).fit(model=_build_lit(mode="pure_physics", use_sink=False), datamodule=dm)
    ns_npz = tmp_path / "eval_ns.npz"
    ns_rep = evaluate_r3_checkpoint(
        build_parser().parse_args(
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
                str(tmp_path / "eval_ns.json"),
                "--save-preds-npz",
                str(ns_npz),
                *sum([["-o", ov] for ov in common_overrides], []),
            ]
        )
    )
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
                    assert alias.name.split(".")[0] not in forbidden_imports
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_imports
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
        assert int(cfg.data.window_len) == 30 and int(cfg.model.window_len) == 30
        assert cfg.callbacks.wdm_visualizer is None
        assert cfg.callbacks.model_checkpoint.monitor == "val/blind_d_mae"

        dm = hydra.utils.instantiate(cfg.data)
        lit = hydra.utils.instantiate(cfg.model)
        assert isinstance(dm, CausalCalibDataModule)
        assert isinstance(lit, RidgeCalibLitModule)
        assert sum(p.numel() for p in lit.parameters() if p.requires_grad) < 250_000
