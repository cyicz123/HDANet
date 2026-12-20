"""Self-contained synthetic pytest contract tests for M19 / A_7 WiFi trigger replay."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import pytest
import scipy.io as scio

from src.data.fusion_datamodule import TOTAL_TIMESTEPS, get_protocol_b_splits
from src.pilots.m19_wifi_trigger import (
    STRATEGIES,
    WIFI_HEIGHT,
    WIFI_WIDTH,
    compute_block_schedules,
    compute_gate_verdict,
    downsample_wifi_to_grid,
    get_protocol_b_segments,
    load_b0_preds,
    load_gt_counts,
    load_video_preds,
    load_wifi_bs1,
    partition_complete_blocks,
    replay_blocks,
    run_m19_replay,
    schedule_uniform,
    schedule_wifi_trigger,
    smooth_wifi_grid_segments,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_SCRIPT = REPO_ROOT / "scripts" / "run_m19_wifi_trigger.py"


def _make_synthetic_dataset(seed: int = 42) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    t = np.arange(TOTAL_TIMESTEPS, dtype=np.float64)

    # Create piecewise spatially shifting WiFi density maps so spatial L1 differs from total count
    wifi = np.zeros((TOTAL_TIMESTEPS, WIFI_HEIGHT, WIFI_WIDTH), dtype=np.float32)
    base_patch = rng.uniform(0.01, 0.05, size=(20, 20)).astype(np.float32)
    for k in range(TOTAL_TIMESTEPS):
        r_blk = (k // 7) % 7
        c_blk = (k // 11) % 4
        wifi[k] = 0.001
        wifi[k, r_blk * 20 : (r_blk + 1) * 20, c_blk * 20 : (c_blk + 1) * 20] += base_patch + 0.02 * (
            1.0 + np.sin(k * 0.17)
        )

    # Synthetic 5-zone integer GT with exact sum column
    gt_5 = np.zeros((TOTAL_TIMESTEPS, 5), dtype=np.float64)
    gt_5[:, 0] = np.round(5 + 3 * np.abs(np.sin(t * 0.03)))
    gt_5[:, 1] = np.round(4 + 2 * np.abs(np.cos(t * 0.05)))
    gt_5[:, 2] = np.round(10 + 6 * np.abs(np.sin(t * 0.07)))
    gt_5[:, 3] = np.round(8 + 5 * np.abs(np.cos(t * 0.09)))
    gt_5[:, 4] = np.round(7 + 4 * np.abs(np.sin(t * 0.11)))
    gt_6 = np.concatenate([gt_5, gt_5.sum(axis=1, keepdims=True)], axis=1)

    video_3 = np.clip(gt_5[:, 2:5] + rng.normal(0.0, 0.5, size=(TOTAL_TIMESTEPS, 3)), 0.0, None)
    b0_5 = np.clip(gt_5 + rng.normal(0.0, 1.2, size=(TOTAL_TIMESTEPS, 5)), 0.0, None)
    return {
        "wifi": wifi,
        "gt_5": gt_5,
        "gt_6": gt_6,
        "video_3": video_3,
        "b0_5": b0_5,
    }


def _write_fixture_files(
    out_dir: Path,
    data: Dict[str, np.ndarray],
    wifi_hdf5: bool = True,
    gt_hdf5: bool = False,
) -> Tuple[Path, Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    _, va_idx, te_idx = get_protocol_b_splits()

    bs1_path = out_dir / "des_maps_wifi_fz15_sigma2_bs1.mat"
    if wifi_hdf5:
        with h5py.File(bs1_path, "w") as f:
            # MATLAB HDF5 reversed axis layout: (80, 140, 2280)
            f.create_dataset("des_maps", data=np.transpose(data["wifi"], (2, 1, 0)))
    else:
        scio.savemat(bs1_path, {"des_maps": data["wifi"]})

    gt_path = out_dir / "gt_counts.mat"
    if gt_hdf5:
        with h5py.File(gt_path, "w") as f:
            f.create_dataset("gt_counts", data=data["gt_6"].T)
    else:
        scio.savemat(gt_path, {"gt_counts": data["gt_6"]})

    vid_npz = out_dir / "video_preds_proto_b.npz"
    np.savez(
        vid_npz,
        val_preds=data["video_3"][va_idx],
        val_indices=va_idx,
        test_preds=data["video_3"][te_idx],
        test_indices=te_idx,
        zone_order=np.array([3, 4, 5], dtype=np.int64),
    )

    b0_npz = out_dir / "b0_preds_proto_b.npz"
    np.savez(
        b0_npz,
        val_preds=data["b0_5"][va_idx],
        val_indices=va_idx,
        test_preds=data["b0_5"][te_idx],
        test_indices=te_idx,
        seen_cameras=np.array([3, 5, 4], dtype=np.int64),
    )
    return bs1_path, vid_npz, b0_npz, gt_path


# ---------------------------------------------------------------------------
# 1. Exact quota invariant across all strategies, offsets, extreme taus, cooldown
# ---------------------------------------------------------------------------
def test_exact_quota_invariant_all_strategies_and_boundaries() -> None:
    data = _make_synthetic_dataset(seed=7)
    grid = downsample_wifi_to_grid(data["wifi"])
    segments = get_protocol_b_segments()
    test_blocks = partition_complete_blocks(segments["test"], block_len=60, offsets=(0, 20, 40))
    smoothed_test = smooth_wifi_grid_segments(grid, segments["test"], smooth_k=1)

    # Exact uniform schedule for block_len=60, quota=6
    u_mask = schedule_uniform(60, 6)
    assert np.array_equal(np.flatnonzero(u_mask), np.array([0, 10, 20, 30, 40, 50]))

    for quota in (6,):
        # All 4 strategies with extreme boundary thresholds and non-zero cooldown
        for tau in (0.0, -1.0, 1e9, float("inf")):
            for cooldown in (0, 15):
                for strat in ("spatial_l1_trigger", "wifi_total_trigger"):
                    masks = compute_block_schedules(
                        strategy=strat,
                        smoothed_grid=smoothed_test,
                        blocks=test_blocks,
                        quota=quota,
                        threshold=tau,
                        cooldown=cooldown,
                    )
                    assert len(masks) == len(test_blocks)
                    for m in masks:
                        assert m.shape == (60,)
                        assert bool(m[0]) is True
                        assert int(m.sum()) == quota

        # Verify cooldown actually prevents early triggers when quota isn't forced
        blk_g = smoothed_test[test_blocks[0].indices]
        m_cd = schedule_wifi_trigger(blk_g, quota=6, threshold=-1.0, metric="spatial_l1", cooldown=15)
        cd_idx = np.flatnonzero(m_cd)
        assert len(cd_idx) == 6
        assert cd_idx[0] == 0
        # First non-forced trigger cannot occur before step 15
        assert cd_idx[1] == 15

        # Uniform & random strategies
        u_masks = compute_block_schedules("uniform", smoothed_test, test_blocks, quota=quota)
        r_masks = compute_block_schedules(
            "random", smoothed_test, test_blocks, quota=quota, rng=np.random.default_rng(123)
        )
        for m in u_masks + r_masks:
            assert bool(m[0]) is True
            assert int(m.sum()) == quota

    # Invalid parameter validation
    with pytest.raises(ValueError):
        schedule_uniform(60, 0)
    with pytest.raises(ValueError):
        schedule_uniform(60, 61)
    with pytest.raises(ValueError):
        schedule_wifi_trigger(smoothed_test[test_blocks[0].indices], quota=6, threshold=0.0, cooldown=-1)
    with pytest.raises(ValueError):
        smooth_wifi_grid_segments(grid, segments["test"], smooth_k=0)


# ---------------------------------------------------------------------------
# 2. Zero future / un-uploaded video peeking
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_zero_unuploaded_video_peeking(strategy: str) -> None:
    data = _make_synthetic_dataset(seed=11)
    grid = downsample_wifi_to_grid(data["wifi"])
    segments = get_protocol_b_segments()
    test_blocks = partition_complete_blocks(segments["test"], block_len=60, offsets=(0, 20, 40))
    smoothed_test = smooth_wifi_grid_segments(grid, segments["test"], smooth_k=1)

    masks = compute_block_schedules(
        strategy=strategy,
        smoothed_grid=smoothed_test,
        blocks=test_blocks,
        quota=6,
        threshold=1.5 if "trigger" in strategy else None,
        cooldown=0,
        rng=np.random.default_rng(0) if strategy == "random" else None,
    )
    ref_trace = replay_blocks(
        strategy=strategy,
        blocks=test_blocks,
        block_masks=masks,
        video_preds_3=data["video_3"],
        b0_preds_5=data["b0_5"],
        gt_5=data["gt_5"],
        gt_total_raw=data["gt_6"][:, 5],
    )

    uploaded_global = set()
    for blk, m in zip(test_blocks, masks):
        uploaded_global.update(blk.indices[m].tolist())

    for poison_val in (np.nan, 1e6):
        poisoned_video = data["video_3"].copy()
        for t in range(TOTAL_TIMESTEPS):
            if t not in uploaded_global:
                poisoned_video[t] = poison_val
        poisoned_trace = replay_blocks(
            strategy=strategy,
            blocks=test_blocks,
            block_masks=masks,
            video_preds_3=poisoned_video,
            b0_preds_5=data["b0_5"],
            gt_5=data["gt_5"],
            gt_total_raw=data["gt_6"][:, 5],
        )
        assert np.isfinite(poisoned_trace.preds).all()
        assert np.array_equal(poisoned_trace.preds, ref_trace.preds)
        assert np.array_equal(poisoned_trace.staleness, ref_trace.staleness)


# ---------------------------------------------------------------------------
# 3. Strict S1+S2 invariance across all strategies & offsets
# ---------------------------------------------------------------------------
def test_strict_s1_s2_invariance(tmp_path: Path) -> None:
    data = _make_synthetic_dataset(seed=19)
    bs1_path, vid_npz, b0_npz, gt_path = _write_fixture_files(tmp_path / "data", data)
    res = run_m19_replay(
        bs1_path=bs1_path,
        video_preds_npz=vid_npz,
        b0_preds_npz=b0_npz,
        gt_path=gt_path,
        output_dir=tmp_path / "out",
        block_len=60,
        quota=6,
        offsets="0,20,40",
        random_seeds=5,
        seed=0,
    )
    assert res["invariants"]["unseen_invariance_ok"] is True
    assert res["invariants"]["max_abs_diff_unseen"] < 1e-8
    for split_key in ("val_metrics", "test_metrics"):
        for strat in STRATEGIES:
            assert res[split_key]["aggregated"]["strategies"][strat]["unseen_max_abs_diff"] < 1e-8
            assert res[split_key]["aggregated"]["strategies"][strat]["unseen_sum_max_abs_diff"] < 1e-8
            for off in ("0", "20", "40"):
                m = res[split_key]["per_offset"][off]["strategies"][strat]
                assert m["unseen_max_abs_diff"] < 1e-8
                assert m["unseen_sum_max_abs_diff"] < 1e-8


# ---------------------------------------------------------------------------
# 4. No cross-gap block stitching & strictly causal within-segment smoothing
# ---------------------------------------------------------------------------
def test_no_cross_gap_block_stitching_and_causal_smoothing() -> None:
    segments = get_protocol_b_segments()
    assert segments["val"] == [(1216, 1444)]
    assert segments["test"] == [(912, 1140), (1976, 2280)]

    val_blocks = partition_complete_blocks(segments["val"], block_len=60, offsets=(0, 20, 40))
    test_blocks = partition_complete_blocks(segments["test"], block_len=60, offsets=(0, 20, 40))

    assert len(val_blocks) == 9  # 3 offsets * 3 blocks
    assert len(test_blocks) == 22  # offset0: 3+5=8, offset20: 3+4=7, offset40: 3+4=7

    for blk in val_blocks + test_blocks:
        assert len(blk.indices) == 60
        assert np.all(np.diff(blk.indices) == 1)

    for blk in test_blocks:
        in_seg0 = bool(blk.indices[0] >= 912 and blk.indices[-1] <= 1139)
        in_seg1 = bool(blk.indices[0] >= 1976 and blk.indices[-1] <= 2279)
        assert in_seg0 != in_seg1  # strictly contained in exactly one contiguous test segment

    # Grid mass preservation
    data = _make_synthetic_dataset(seed=23)
    grid = downsample_wifi_to_grid(data["wifi"])
    assert grid.shape == (TOTAL_TIMESTEPS, 7, 4)
    np.testing.assert_allclose(
        grid.sum(axis=(1, 2)),
        data["wifi"].astype(np.float64).sum(axis=(1, 2)),
        rtol=1e-10,
        atol=1e-10,
    )

    # smooth_k=1 exact identity inside segments, NaN outside
    sm1 = smooth_wifi_grid_segments(grid, segments["test"], smooth_k=1)
    assert np.array_equal(sm1[912:1140], grid[912:1140])
    assert np.array_equal(sm1[1976:2280], grid[1976:2280])
    assert np.isnan(sm1[1140:1976]).all()
    assert np.isnan(sm1[:912]).all()

    # smooth_k=5 never leaks from guard blocks / other segments / future timestamps
    sm5_base = smooth_wifi_grid_segments(grid, segments["test"], smooth_k=5)
    grid_mut_outside = grid.copy()
    grid_mut_outside[:912] = 9999.0
    grid_mut_outside[1140:1976] = -9999.0
    sm5_mut_outside = smooth_wifi_grid_segments(grid_mut_outside, segments["test"], smooth_k=5)
    assert np.array_equal(sm5_base[912:1140], sm5_mut_outside[912:1140])
    assert np.array_equal(sm5_base[1976:2280], sm5_mut_outside[1976:2280])

    # Mutating seg0 must not affect seg1 (even boundary t=1976)
    grid_mut_seg0 = grid.copy()
    grid_mut_seg0[912:1140] = 12345.0
    sm5_mut_seg0 = smooth_wifi_grid_segments(grid_mut_seg0, segments["test"], smooth_k=5)
    assert np.array_equal(sm5_base[1976:2280], sm5_mut_seg0[1976:2280])

    # Causality: mutating future t > 1990 must not change smoothed value at t=1990
    grid_mut_future = grid.copy()
    grid_mut_future[1991:2280] = 77777.0
    sm5_mut_future = smooth_wifi_grid_segments(grid_mut_future, segments["test"], smooth_k=5)
    assert np.array_equal(sm5_base[1976:1991], sm5_mut_future[1976:1991])
    assert not np.array_equal(sm5_base[1991], sm5_mut_future[1991])


# ---------------------------------------------------------------------------
# 5. Zero test-set leakage in threshold selection
# ---------------------------------------------------------------------------
def test_zero_test_set_leakage_in_threshold_selection(tmp_path: Path) -> None:
    _, _, te_idx = get_protocol_b_splits()
    base_data = _make_synthetic_dataset(seed=31)
    mut_data = {k: v.copy() for k, v in base_data.items()}
    mut_data["wifi"][te_idx] = mut_data["wifi"][te_idx] * 500.0 + 42.0
    mut_data["gt_5"][te_idx] = mut_data["gt_5"][te_idx] * 3.0 + 7.0
    mut_data["gt_6"][te_idx, :5] = mut_data["gt_5"][te_idx]
    mut_data["gt_6"][te_idx, 5] = mut_data["gt_5"][te_idx].sum(axis=1)
    mut_data["video_3"][te_idx] = mut_data["video_3"][te_idx] * 10.0 + 99.0

    f_base = _write_fixture_files(tmp_path / "base_data", base_data)
    f_mut = _write_fixture_files(tmp_path / "mut_data", mut_data)

    r_base = run_m19_replay(*f_base, output_dir=tmp_path / "out_base", random_seeds=5, seed=0, smooth_k=3)
    r_mut = run_m19_replay(*f_mut, output_dir=tmp_path / "out_mut", random_seeds=5, seed=0, smooth_k=3)

    assert r_base["locked_thresholds"] == r_mut["locked_thresholds"]
    assert r_base["val_metrics"] == r_mut["val_metrics"]
    assert r_base["test_metrics"] != r_mut["test_metrics"]


# ---------------------------------------------------------------------------
# 6. MAT/HDF5 loaders & video/B0 directory resolution
# ---------------------------------------------------------------------------
def test_mat_hdf5_loaders_and_video_dir_modes(tmp_path: Path) -> None:
    data = _make_synthetic_dataset(seed=37)
    _, va_idx, te_idx = get_protocol_b_splits()

    # SciPy .mat (2280, 140, 80), HDF5 v7.3 (80, 140, 2280), 4D singleton (2280, 1, 140, 80)
    p_scipy = tmp_path / "bs1_scipy.mat"
    scio.savemat(p_scipy, {"des_maps": data["wifi"]})
    p_hdf5 = tmp_path / "bs1_hdf5.mat"
    with h5py.File(p_hdf5, "w") as f:
        f.create_dataset("des_maps", data=np.transpose(data["wifi"], (2, 1, 0)))
    p_4d = tmp_path / "bs1_4d.mat"
    scio.savemat(p_4d, {"des_maps": np.expand_dims(data["wifi"], axis=1)})

    for p in (p_scipy, p_hdf5, p_4d):
        loaded = load_wifi_bs1(p)
        assert loaded.shape == (TOTAL_TIMESTEPS, WIFI_HEIGHT, WIFI_WIDTH)
        assert loaded.dtype == np.float32
        assert np.array_equal(loaded, data["wifi"])

    # Invalid shape raises ValueError
    p_bad = tmp_path / "bs1_bad.mat"
    scio.savemat(p_bad, {"des_maps": np.zeros((10, 20, 30), dtype=np.float32)})
    with pytest.raises(ValueError):
        load_wifi_bs1(p_bad)

    # GT scipy vs HDF5 transposed
    gt_scipy = tmp_path / "gt_scipy.mat"
    scio.savemat(gt_scipy, {"gt_counts": data["gt_6"]})
    gt_hdf5 = tmp_path / "gt_hdf5.mat"
    with h5py.File(gt_hdf5, "w") as f:
        f.create_dataset("gt_counts", data=data["gt_6"].T)

    gt5_s, gtt_s = load_gt_counts(gt_scipy)
    gt5_h, gtt_h = load_gt_counts(gt_hdf5)
    assert np.array_equal(gt5_s, gt5_h)
    assert np.array_equal(gtt_s, gtt_h)

    # Video preds: [3, 5, 4] metadata reordering -> canonical [S3, S4, S5]
    vid_reordered = data["video_3"][:, [0, 2, 1]]  # S3, S5, S4
    p_reord = tmp_path / "vid_reord.npz"
    np.savez(
        p_reord,
        val_preds=vid_reordered[va_idx],
        val_indices=va_idx,
        test_preds=vid_reordered[te_idx],
        test_indices=te_idx,
        seen_cameras=np.array([3, 5, 4], dtype=np.int64),
    )
    v_reord, meta_r = load_video_preds(p_reord, va_idx=va_idx, te_idx=te_idx)
    assert meta_r["resolved_zone_order"] == [3, 4, 5]
    assert np.array_equal(v_reord[va_idx], data["video_3"][va_idx])
    assert np.array_equal(v_reord[te_idx], data["video_3"][te_idx])

    # Video preds: (2280, 5) full array
    p_full5 = tmp_path / "vid_full5.npz"
    full5 = np.zeros((TOTAL_TIMESTEPS, 5), dtype=np.float64)
    full5[:, 2:5] = data["video_3"]
    np.savez(p_full5, preds=full5)
    v_full5, _ = load_video_preds(p_full5, va_idx=va_idx, te_idx=te_idx)
    assert np.array_equal(v_full5[va_idx], data["video_3"][va_idx])
    assert np.array_equal(v_full5[te_idx], data["video_3"][te_idx])

    # Video preds: directory with val.npz & test.npz
    dir_vt = tmp_path / "vid_dir_vt"
    dir_vt.mkdir()
    np.savez(dir_vt / "val.npz", preds=data["video_3"][va_idx], indices=va_idx)
    np.savez(dir_vt / "test.npz", preds=data["video_3"][te_idx], indices=te_idx)
    v_dir_vt, _ = load_video_preds(dir_vt, va_idx=va_idx, te_idx=te_idx)
    assert np.array_equal(v_dir_vt[va_idx], data["video_3"][va_idx])
    assert np.array_equal(v_dir_vt[te_idx], data["video_3"][te_idx])

    # Video preds: directory with per-camera files cam3.npz, cam4.npz, cam5.npz
    dir_cam = tmp_path / "vid_dir_cam"
    dir_cam.mkdir()
    for col_i, cam_id in enumerate((3, 4, 5)):
        np.savez(
            dir_cam / f"cam{cam_id}.npz",
            val_preds=data["video_3"][va_idx, col_i],
            val_indices=va_idx,
            test_preds=data["video_3"][te_idx, col_i],
            test_indices=te_idx,
        )
    v_dir_cam, _ = load_video_preds(dir_cam, va_idx=va_idx, te_idx=te_idx)
    assert np.array_equal(v_dir_cam[va_idx], data["video_3"][va_idx])
    assert np.array_equal(v_dir_cam[te_idx], data["video_3"][te_idx])

    # B0 preds: directory with val.npz & test.npz
    b0_dir = tmp_path / "b0_dir_vt"
    b0_dir.mkdir()
    np.savez(b0_dir / "val.npz", preds=data["b0_5"][va_idx], indices=va_idx)
    np.savez(b0_dir / "test.npz", preds=data["b0_5"][te_idx], indices=te_idx)
    b0_loaded, _ = load_b0_preds(b0_dir, va_idx=va_idx, te_idx=te_idx)
    assert np.array_equal(b0_loaded[va_idx], data["b0_5"][va_idx])
    assert np.array_equal(b0_loaded[te_idx], data["b0_5"][te_idx])


# ---------------------------------------------------------------------------
# 7. End-to-end CLI execution, artifact contracts & deterministic reproducibility
# ---------------------------------------------------------------------------
def test_cli_end_to_end_and_reproducibility(tmp_path: Path) -> None:
    data = _make_synthetic_dataset(seed=53)
    bs1_path, vid_npz, b0_npz, gt_path = _write_fixture_files(
        tmp_path / "inputs", data, wifi_hdf5=True, gt_hdf5=False
    )

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    for out_dir in (out1, out2):
        cmd = [
            sys.executable,
            str(CLI_SCRIPT),
            "--bs1-path",
            str(bs1_path),
            "--video-preds-npz",
            str(vid_npz),
            "--b0-preds-npz",
            str(b0_npz),
            "--gt-path",
            str(gt_path),
            "--block-len",
            "60",
            "--quota",
            "6",
            "--offsets",
            "0,20,40",
            "--random-seeds",
            "10",
            "--seed",
            "0",
            "--smooth-k",
            "1",
            "--cooldown",
            "0",
            "--output-dir",
            str(out_dir),
        ]
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
        stdout_json = json.loads(proc.stdout)
        assert stdout_json["gate_status"] in {"green", "yellow", "red"}

    r1_path = out1 / "m19_results.json"
    r2_path = out2 / "m19_results.json"
    t1_path = out1 / "m19_traces.npz"
    t2_path = out2 / "m19_traces.npz"
    assert r1_path.is_file() and r2_path.is_file()
    assert t1_path.is_file() and t2_path.is_file()

    # Strict RFC 8259 JSON parse check (reject NaN/Infinity tokens)
    def _reject_constants(tok: str) -> None:
        raise ValueError(f"Non-standard JSON constant found: {tok}")

    r1 = json.loads(r1_path.read_text(encoding="utf-8"), parse_constant=_reject_constants)
    r2 = json.loads(r2_path.read_text(encoding="utf-8"), parse_constant=_reject_constants)

    assert r1["seed"] == 0
    assert r1["split_protocol"] == "contiguous_guard"
    assert isinstance(r1["git_commit"], str) and len(r1["git_commit"]) >= 7
    assert r1["evaluation_type"] == "real_gt"
    assert r1["gate_status"] in {"green", "yellow", "red"}
    assert r1["invariants"] == {
        "exact_quota_ok": True,
        "max_abs_diff_unseen": 0.0,
        "unseen_invariance_ok": True,
        "no_cross_gap_blocks_ok": True,
    }
    sp_test = r1["test_metrics"]["aggregated"]["strategies"]["spatial_l1_trigger"]
    assert sp_test["frame_reduction_pct"] == pytest.approx(90.0)
    assert sp_test["total_uploaded_frames_3cam"] == 22 * 6 * 3
    assert sp_test["full_rate_frames_3cam"] == 22 * 60 * 3

    # Reproducibility (ignoring output directory path fields)
    r1_cmp = {k: v for k, v in r1.items() if k not in ("cli_args", "artifacts")}
    r2_cmp = {k: v for k, v in r2.items() if k not in ("cli_args", "artifacts")}
    assert r1_cmp == r2_cmp

    # Trace NPZ contract
    expected_n = 22 * 60
    with np.load(t1_path, allow_pickle=False) as z1, np.load(t2_path, allow_pickle=False) as z2:
        assert set(z1.files) == set(z2.files)
        for key in z1.files:
            assert np.array_equal(z1[key], z2[key]), f"Mismatch across repeated runs for {key}"

        assert z1["preds"].shape == (expected_n, 5)
        assert z1["targets"].shape == (expected_n, 5)
        assert z1["gt_total_raw"].shape == (expected_n,)
        assert z1["indices"].shape == (expected_n,)
        assert np.array_equal(z1["seen_cameras"], np.array([3, 5, 4]))
        assert np.array_equal(z1["unseen_indices"], np.array([0, 1]))
        assert np.isfinite(z1["preds"]).all()
        assert np.allclose(z1["targets"].sum(axis=1), z1["gt_total_raw"])
        assert z1["spatial_l1_block_masks"].shape == (22, 60)
        assert np.all(z1["spatial_l1_block_masks"].sum(axis=1) == 6)
        assert np.all(z1["wifi_total_block_masks"].sum(axis=1) == 6)
        assert np.all(z1["uniform_block_masks"].sum(axis=1) == 6)
        assert np.all(z1["random_seed0_block_masks"].sum(axis=1) == 6)


# ---------------------------------------------------------------------------
# 8. Gate verdict logic
# ---------------------------------------------------------------------------
def test_gate_verdict_logic() -> None:
    s_green, _ = compute_gate_verdict(
        {"relative_improvements": {"improv_vs_uniform_pct": 3.5, "improv_vs_wifi_total_pct": 1.5}},
        exact_quota_ok=True,
        unseen_max_abs_diff=0.0,
    )
    assert s_green == "green"

    s_yellow, _ = compute_gate_verdict(
        {"relative_improvements": {"improv_vs_uniform_pct": 1.0, "improv_vs_wifi_total_pct": 0.2}},
        exact_quota_ok=True,
        unseen_max_abs_diff=0.0,
    )
    assert s_yellow == "yellow"

    s_red_perf, _ = compute_gate_verdict(
        {"relative_improvements": {"improv_vs_uniform_pct": -0.5, "improv_vs_wifi_total_pct": 0.5}},
        exact_quota_ok=True,
        unseen_max_abs_diff=0.0,
    )
    assert s_red_perf == "red"

    s_red_quota, _ = compute_gate_verdict(
        {"relative_improvements": {"improv_vs_uniform_pct": 10.0, "improv_vs_wifi_total_pct": 10.0}},
        exact_quota_ok=False,
        unseen_max_abs_diff=0.0,
    )
    assert s_red_quota == "red"

    s_red_drift, _ = compute_gate_verdict(
        {"relative_improvements": {"improv_vs_uniform_pct": 10.0, "improv_vs_wifi_total_pct": 10.0}},
        exact_quota_ok=True,
        unseen_max_abs_diff=1e-4,
    )
    assert s_red_drift == "red"


# ---------------------------------------------------------------------------
# 9. Codex R1 regression: explicit 5-col & 3-col zone_order metadata handling
# ---------------------------------------------------------------------------
def test_explicit_zone_order_5col_and_3col_and_eval_offline_compat(tmp_path: Path) -> None:
    _, va_idx, te_idx = get_protocol_b_splits()
    t = np.arange(TOTAL_TIMESTEPS, dtype=np.float64)[:, None]
    # Distinct per-zone signatures: col z (1-based) = 10000*z + t
    canon_5 = np.concatenate([10000.0 * z + t for z in (1, 2, 3, 4, 5)], axis=1)
    expected_vis_3 = canon_5[:, [2, 3, 4]]  # [S3, S4, S5]

    perm_order = [3, 5, 4, 2, 1]
    perm_idx_5 = [z - 1 for z in perm_order]  # [2, 4, 3, 1, 0]
    permuted_5 = canon_5[:, perm_idx_5]

    # (a) 5-column video NPZ with explicit zone_order=[3, 5, 4, 2, 1]
    p_v5_perm = tmp_path / "vid_5col_perm.npz"
    np.savez(
        p_v5_perm,
        val_preds=permuted_5[va_idx],
        val_indices=va_idx,
        test_preds=permuted_5[te_idx],
        test_indices=te_idx,
        zone_order=np.array(perm_order, dtype=np.int64),
    )
    loaded_v5_perm, _ = load_video_preds(p_v5_perm, va_idx=va_idx, te_idx=te_idx)
    assert np.array_equal(loaded_v5_perm[va_idx], expected_vis_3[va_idx])
    assert np.array_equal(loaded_v5_perm[te_idx], expected_vis_3[te_idx])

    # (b) 5-column eval_offline.py format: canonical [S1..S5] with seen_cameras=[3, 5, 4] (NO zone_order)
    p_v5_eval = tmp_path / "vid_5col_eval_offline.npz"
    np.savez(
        p_v5_eval,
        preds=canon_5,
        seen_cameras=np.array([3, 5, 4], dtype=np.int64),
    )
    loaded_v5_eval, _ = load_video_preds(p_v5_eval, va_idx=va_idx, te_idx=te_idx)
    assert np.array_equal(loaded_v5_eval[va_idx], expected_vis_3[va_idx])
    assert np.array_equal(loaded_v5_eval[te_idx], expected_vis_3[te_idx])

    # (c) 5-column NPZ with wrong-length explicit zone_order must fail loudly
    p_v5_bad = tmp_path / "vid_5col_bad_order.npz"
    np.savez(
        p_v5_bad,
        preds=canon_5,
        zone_order=np.array([3, 5, 4], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="5-column zone_order"):
        load_video_preds(p_v5_bad, va_idx=va_idx, te_idx=te_idx)

    # (d) 3-column video NPZ with explicit zone_order=[3, 5, 4]
    perm_3_data = canon_5[:, [2, 4, 3]]  # [S3, S5, S4]
    p_v3_perm = tmp_path / "vid_3col_perm.npz"
    np.savez(
        p_v3_perm,
        val_preds=perm_3_data[va_idx],
        val_indices=va_idx,
        test_preds=perm_3_data[te_idx],
        test_indices=te_idx,
        zone_order=np.array([3, 5, 4], dtype=np.int64),
    )
    loaded_v3_perm, _ = load_video_preds(p_v3_perm, va_idx=va_idx, te_idx=te_idx)
    assert np.array_equal(loaded_v3_perm[va_idx], expected_vis_3[va_idx])
    assert np.array_equal(loaded_v3_perm[te_idx], expected_vis_3[te_idx])

    # (e) Conflicting explicit override vs file metadata raises ValueError
    with pytest.raises(ValueError, match="Conflicting zone_order"):
        load_video_preds(p_v3_perm, va_idx=va_idx, te_idx=te_idx, zone_order="3,4,5")

    # (f) 3-column video NPZ without metadata accepts explicit override="3,5,4"
    p_v3_nometa = tmp_path / "vid_3col_nometa.npz"
    np.savez(p_v3_nometa, preds=perm_3_data)
    loaded_v3_ov, _ = load_video_preds(p_v3_nometa, va_idx=va_idx, te_idx=te_idx, zone_order="3,5,4")
    assert np.array_equal(loaded_v3_ov[va_idx], expected_vis_3[va_idx])
    assert np.array_equal(loaded_v3_ov[te_idx], expected_vis_3[te_idx])

    # (g) B0 5-column NPZ honors explicit zone_order=[3, 5, 4, 2, 1] and preserves eval_offline format
    p_b0_perm = tmp_path / "b0_5col_perm.npz"
    np.savez(p_b0_perm, preds=permuted_5, zone_order=np.array(perm_order, dtype=np.int64))
    b0_perm, _ = load_b0_preds(p_b0_perm, va_idx=va_idx, te_idx=te_idx)
    assert np.array_equal(b0_perm[va_idx], canon_5[va_idx])
    assert np.array_equal(b0_perm[te_idx], canon_5[te_idx])

    p_b0_eval = tmp_path / "b0_5col_eval_offline.npz"
    np.savez(p_b0_eval, preds=canon_5, seen_cameras=np.array([3, 5, 4], dtype=np.int64))
    b0_eval, _ = load_b0_preds(p_b0_eval, va_idx=va_idx, te_idx=te_idx)
    assert np.array_equal(b0_eval[va_idx], canon_5[va_idx])
    assert np.array_equal(b0_eval[te_idx], canon_5[te_idx])


# ---------------------------------------------------------------------------
# 10. Codex R1 regression: split-labeled full-length test cannot overwrite val
# ---------------------------------------------------------------------------
def test_split_isolation_full_length_test_cannot_overwrite_val(tmp_path: Path) -> None:
    _, va_idx, te_idx = get_protocol_b_splits()
    data = _make_synthetic_dataset(seed=71)

    # Create dir fixture with clean val.npz and full-length 2280-row test.npz
    def _build_split_dirs(subdir: Path, corrupt_val_in_test: bool, with_full_indices: bool) -> Tuple[Path, Path, Path, Path]:
        subdir.mkdir(parents=True, exist_ok=True)
        bs1_path = subdir / "bs1.mat"
        scio.savemat(bs1_path, {"des_maps": data["wifi"]})
        gt_path = subdir / "gt_counts.mat"
        scio.savemat(gt_path, {"gt_counts": data["gt_6"]})

        vid_dir = subdir / "vid"
        vid_dir.mkdir()
        np.savez(vid_dir / "val.npz", preds=data["video_3"][va_idx], indices=va_idx)
        vid_test_full = data["video_3"].copy()
        if corrupt_val_in_test:
            vid_test_full[va_idx] = 99999.0
        if with_full_indices:
            np.savez(vid_dir / "test.npz", preds=vid_test_full, indices=np.arange(TOTAL_TIMESTEPS, dtype=np.int64))
        else:
            np.savez(vid_dir / "test.npz", preds=vid_test_full)

        b0_dir = subdir / "b0"
        b0_dir.mkdir()
        np.savez(b0_dir / "val.npz", preds=data["b0_5"][va_idx], indices=va_idx)
        b0_test_full = data["b0_5"].copy()
        if corrupt_val_in_test:
            b0_test_full[va_idx] = -88888.0
        if with_full_indices:
            np.savez(b0_dir / "test.npz", preds=b0_test_full, indices=np.arange(TOTAL_TIMESTEPS, dtype=np.int64))
        else:
            np.savez(b0_dir / "test.npz", preds=b0_test_full)

        return bs1_path, vid_dir, b0_dir, gt_path

    for with_idx in (False, True):
        clean_files = _build_split_dirs(tmp_path / f"clean_{with_idx}", corrupt_val_in_test=False, with_full_indices=with_idx)
        dirty_files = _build_split_dirs(tmp_path / f"dirty_{with_idx}", corrupt_val_in_test=True, with_full_indices=with_idx)

        v_dirty, _ = load_video_preds(dirty_files[1], va_idx=va_idx, te_idx=te_idx)
        assert np.array_equal(v_dirty[va_idx], data["video_3"][va_idx])
        assert np.array_equal(v_dirty[te_idx], data["video_3"][te_idx])

        b_dirty, _ = load_b0_preds(dirty_files[2], va_idx=va_idx, te_idx=te_idx)
        assert np.array_equal(b_dirty[va_idx], data["b0_5"][va_idx])
        assert np.array_equal(b_dirty[te_idx], data["b0_5"][te_idx])

        r_clean = run_m19_replay(*clean_files, output_dir=tmp_path / f"out_clean_{with_idx}", random_seeds=5, seed=0)
        r_dirty = run_m19_replay(*dirty_files, output_dir=tmp_path / f"out_dirty_{with_idx}", random_seeds=5, seed=0)
        assert r_clean["locked_thresholds"] == r_dirty["locked_thresholds"]
        assert r_clean["val_metrics"] == r_dirty["val_metrics"]
        assert r_clean["test_metrics"] == r_dirty["test_metrics"]

    # Single NPZ with full-length val_preds (corrupt at te_idx) & test_preds (corrupt at va_idx)
    p_single = tmp_path / "single_full_split_keys.npz"
    va_full_corrupt = data["video_3"].copy()
    va_full_corrupt[te_idx] = -77777.0
    te_full_corrupt = data["video_3"].copy()
    te_full_corrupt[va_idx] = 77777.0
    np.savez(p_single, val_preds=va_full_corrupt, test_preds=te_full_corrupt)
    v_single, _ = load_video_preds(p_single, va_idx=va_idx, te_idx=te_idx)
    assert np.array_equal(v_single[va_idx], data["video_3"][va_idx])
    assert np.array_equal(v_single[te_idx], data["video_3"][te_idx])

    # Partial cross-split indices in test.npz MUST raise ValueError
    cross_dir = tmp_path / "cross_split"
    cross_dir.mkdir()
    np.savez(cross_dir / "val.npz", preds=data["video_3"][va_idx], indices=va_idx)
    bad_te_idx = np.concatenate([te_idx, va_idx[:1]])
    np.savez(cross_dir / "test.npz", preds=data["video_3"][bad_te_idx], indices=bad_te_idx)
    with pytest.raises(ValueError, match="Cross-split index contamination"):
        load_video_preds(cross_dir, va_idx=va_idx, te_idx=te_idx)
