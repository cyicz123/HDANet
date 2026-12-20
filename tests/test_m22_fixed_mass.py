"""Self-contained contract tests for M22 / A_10 fixed-mass spatial allocation."""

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
import torch

from src.data.fusion_datamodule import TOTAL_TIMESTEPS, get_protocol_b_splits
from src.pilots.m22_fixed_mass import (
    CONTROL_NAMES,
    LEARNED_CONTROLS,
    WIFI_CONTROLS,
    WIFI_RAW_H,
    WIFI_RAW_W,
    WIFI_SPATIAL_DIM,
    load_gt_counts,
    load_predictions_array,
    load_video_features,
    load_wifi_spatial_features,
    normalize_wifi_spatial,
    run_m22_experiment,
    sigmoid,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_SCRIPT = REPO_ROOT / "scripts" / "run_m22_fixed_mass.py"


def _make_synthetic_dataset(
    seed: int = 42,
    inject_zero_mass: bool = True,
    inject_negative_b0_mass: bool = False,
) -> Dict[str, np.ndarray]:
    """Create a synthetic 2280-timestep dataset with clean spatial WiFi share signal."""
    rng = np.random.default_rng(seed)

    # Raw WiFi spatial density (2280, 7, 4), strictly non-negative
    raw_grid = rng.uniform(0.05, 1.0, size=(TOTAL_TIMESTEPS, 7, 4)).astype(np.float64)
    # Create a strong spatial contrast between left half (cols 0..1) and right half (cols 2..3)
    bias_profile = rng.uniform(-1.0, 1.0, size=(TOTAL_TIMESTEPS,))
    raw_grid[:, :, :2] *= np.exp(1.2 * bias_profile)[:, None, None]
    raw_grid[:, :, 2:] *= np.exp(-1.2 * bias_profile)[:, None, None]
    # Multiply each timestep by an arbitrary scale factor to prove total mass is divided out
    scale_factors = rng.uniform(0.1, 50.0, size=(TOTAL_TIMESTEPS, 1, 1))
    raw_grid = raw_grid * scale_factors
    wifi_norm = normalize_wifi_spatial(raw_grid.reshape(TOTAL_TIMESTEPS, WIFI_SPATIAL_DIM))

    # Ground-truth spatial share driven purely by normalized WiFi pattern (left vs right cells)
    w_true = np.zeros(WIFI_SPATIAL_DIM, dtype=np.float64)
    for r in range(7):
        for c in range(4):
            w_true[r * 4 + c] = 4.0 if c < 2 else -4.0
    wifi_centered = wifi_norm - wifi_norm.mean(axis=0, keepdims=True)
    true_share = sigmoid(wifi_centered @ w_true * 3.0 + 0.15)

    # Ground-truth 5-zone integer counts
    gt_unseen_mass = rng.integers(4, 30, size=(TOTAL_TIMESTEPS,)).astype(np.float64)
    gt_s1 = np.rint(true_share * gt_unseen_mass)
    gt_s2 = gt_unseen_mass - gt_s1
    gt_seen = rng.integers(1, 20, size=(TOTAL_TIMESTEPS, 3)).astype(np.float64)
    gt_counts = np.column_stack([gt_s1, gt_s2, gt_seen])

    # Visible 3-camera foreground fractions (weakly correlated with seen zones)
    video_features = np.clip(
        0.05 + 0.02 * gt_seen + rng.normal(0.0, 0.02, size=(TOTAL_TIMESTEPS, 3)),
        0.0,
        1.0,
    )

    # Frozen B0 predictions with imperfect mass AND imperfect split (opposite-bias noise)
    noise_mass = rng.normal(0.0, 3.0, size=(TOTAL_TIMESTEPS,))
    h_b0 = np.maximum(gt_unseen_mass + noise_mass, 0.5)
    noisy_b0_share = np.clip(
        0.5 + rng.normal(0.0, 0.15, size=(TOTAL_TIMESTEPS,)), 0.05, 0.95
    )
    b0_s1 = noisy_b0_share * h_b0
    b0_s2 = h_b0 - b0_s1
    b0_seen = np.maximum(gt_seen + rng.normal(0.0, 1.5, size=(TOTAL_TIMESTEPS, 3)), 0.0)
    b0_preds = np.column_stack([b0_s1, b0_s2, b0_seen])

    # Separate frozen video predictions for visible zones S3/S4/S5
    video_preds = b0_preds.copy()
    video_preds[:, 2:5] = np.maximum(
        gt_seen + rng.normal(0.0, 0.8, size=(TOTAL_TIMESTEPS, 3)), 0.0
    )

    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    if inject_zero_mass:
        # Inject zero unseen mass samples into train, val, and test
        for idx_arr in (tr_idx, va_idx, te_idx):
            zero_t = idx_arr[:5]
            gt_counts[zero_t, 0] = 0.0
            gt_counts[zero_t, 1] = 0.0
    if inject_negative_b0_mass:
        # Test clamping when raw B0 S1 + S2 < 0 and negative single-zone with non-negative sum
        b0_preds[tr_idx[10], 0] = -1.5
        b0_preds[tr_idx[10], 1] = -0.5
        b0_preds[va_idx[10], 0] = -2.0
        b0_preds[va_idx[10], 1] = 1.0
        b0_preds[te_idx[10], 0] = -0.5
        b0_preds[te_idx[10], 1] = -0.2
        b0_preds[te_idx[11], 0] = -0.5
        b0_preds[te_idx[11], 1] = 4.5  # raw_sum = +4.0 >= 0, kept losslessly

    # Build a synthetic perturbed WiFi source (spatially scrambled grid)
    perm_cols = rng.permutation(WIFI_SPATIAL_DIM)
    pert_wifi_norm = wifi_norm[:, perm_cols].copy()

    return {
        "raw_grid": raw_grid,
        "wifi_norm": wifi_norm,
        "pert_wifi_norm": pert_wifi_norm,
        "video_features": video_features,
        "gt_counts": gt_counts,
        "b0_preds": b0_preds,
        "video_preds": video_preds,
    }


def _assert_all_finite(obj) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _assert_all_finite(v)
    elif isinstance(obj, list):
        for v in obj:
            _assert_all_finite(v)
    elif isinstance(obj, (float, np.floating)):
        assert np.isfinite(obj), f"Found non-finite float: {obj}"


def _write_h5_wifi_mat(path: Path, maps_t_h_w: np.ndarray, key: str = "des_maps") -> None:
    """Write WiFi maps in MATLAB v7.3 HDF5 column-major order ``(W, H, T)``."""
    with h5py.File(str(path), "w") as fh:
        fh.create_dataset(key, data=np.transpose(maps_t_h_w).astype(np.float32))


def _write_gt_mat(path: Path, gt_5: np.ndarray, use_h5: bool = False) -> None:
    gt_6 = np.column_stack([gt_5, gt_5.sum(axis=1)]).astype(np.float64)
    if use_h5:
        with h5py.File(str(path), "w") as fh:
            fh.create_dataset("gt_counts", data=np.transpose(gt_6))
    else:
        scio.savemat(str(path), {"gt_counts": gt_6})


# ---------------------------------------------------------------------------
# 1. Strict conservation, invariance & zero-mass handling (both losses)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("loss_type", ["weighted_l1", "weighted_bce"])
def test_conservation_invariance_and_zero_mass_exclusion(loss_type: str) -> None:
    data = _make_synthetic_dataset(
        seed=7, inject_zero_mass=True, inject_negative_b0_mass=True
    )
    results, npz_payload, _ = run_m22_experiment(
        b0_preds=data["b0_preds"],
        gt_counts=data["gt_counts"],
        video_features=data["video_features"],
        wifi_norm_features=data["wifi_norm"],
        video_preds=data["video_preds"],
        loss_type=loss_type,
        reg_grid=(1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0),
        seed=0,
        perturbed_wifi_norm={"scrambled": data["pert_wifi_norm"]},
        run_spatial_perm=True,
        n_spatial_perms=3,
    )

    _assert_all_finite(results)
    assert results["valid_share_counts"]["train_zero_mass"] == 5
    assert results["valid_share_counts"]["val_zero_mass"] == 5
    assert results["valid_share_counts"]["test_zero_mass"] == 5
    assert results["conservation"]["n_clamped_negative_mass_total"] == 3
    assert results["conservation"]["n_clamped_negative_mass_by_split"] == {
        "train": 1,
        "val": 1,
        "test": 1,
    }

    for split in ("val", "test"):
        u_vals = []
        tot_vals = []
        for ctrl in CONTROL_NAMES:
            m = results["controls"][ctrl][split]
            assert m["max_conservation_err"] < 1e-5
            u_vals.append(m["U"])
            tot_vals.append(m["total_mae"])
        assert float(np.var(u_vals)) < 1e-5
        assert float(np.var(tot_vals)) < 1e-5
        assert max(u_vals) - min(u_vals) < 1e-5
        assert max(tot_vals) - min(tot_vals) < 1e-5

    # Perturbation runs also conserve H(t) and U strictly
    base_u = results["controls"]["orig_b0_split"]["test"]["U"]
    base_tot = results["controls"]["orig_b0_split"]["test"]["total_mae"]
    for ctrl in WIFI_CONTROLS:
        pm = results["perturbations"]["external"]["scrambled"][ctrl]
        assert pm["max_conservation_err"] < 1e-5
        assert abs(pm["U"] - base_u) < 1e-5
        assert abs(pm["total_mae"] - base_tot) < 1e-5
        perm_sum = results["perturbations"]["spatial_perm"]["summary"][ctrl]
        assert perm_sum["max_conservation_err"] < 1e-5

    # All saved arrays finite
    for key, arr in npz_payload.items():
        if np.issubdtype(np.asarray(arr).dtype, np.number):
            assert np.all(np.isfinite(arr)), f"Non-finite values in npz[{key}]"


# ---------------------------------------------------------------------------
# 2. Zero validation / test leakage
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("loss_type", ["weighted_l1", "weighted_bce"])
def test_zero_val_and_test_leakage(loss_type: str) -> None:
    data = _make_synthetic_dataset(seed=11, inject_zero_mass=True)
    tr_idx, va_idx, te_idx = get_protocol_b_splits()

    res_base, _, models_base = run_m22_experiment(
        b0_preds=data["b0_preds"],
        gt_counts=data["gt_counts"],
        video_features=data["video_features"],
        wifi_norm_features=data["wifi_norm"],
        loss_type=loss_type,
        reg_grid=(1e-4, 1e-2, 1.0, 10.0),
        seed=0,
        run_spatial_perm=False,
    )

    # (A) Mutating BOTH val and test features/targets leaves train scaler and p_const bit-identical
    vid_mut_vt = data["video_features"].copy()
    wifi_mut_vt = data["wifi_norm"].copy()
    gt_mut_vt = data["gt_counts"].copy()
    vid_mut_vt[va_idx] = 999.0
    vid_mut_vt[te_idx] = -777.0
    wifi_mut_vt[va_idx] = 50.0
    wifi_mut_vt[te_idx] = -30.0
    gt_mut_vt[va_idx, :2] = np.array([100.0, 0.0])
    gt_mut_vt[te_idx, :2] = np.array([0.0, 200.0])

    res_vt, _, models_vt = run_m22_experiment(
        b0_preds=data["b0_preds"],
        gt_counts=gt_mut_vt,
        video_features=vid_mut_vt,
        wifi_norm_features=wifi_mut_vt,
        loss_type=loss_type,
        reg_grid=(1e-4, 1e-2, 1.0, 10.0),
        seed=0,
        run_spatial_perm=False,
    )
    assert res_base["train_const_share"]["p_const"] == res_vt["train_const_share"]["p_const"]
    for ctrl in LEARNED_CONTROLS:
        assert np.array_equal(models_base[ctrl].scaler.mean, models_vt[ctrl].scaler.mean)
        assert np.array_equal(models_base[ctrl].scaler.std, models_vt[ctrl].scaler.std)

    # (B) Mutating ONLY test features/targets leaves selected reg and fitted (W, b) bit-identical
    vid_mut_te = data["video_features"].copy()
    wifi_mut_te = data["wifi_norm"].copy()
    gt_mut_te = data["gt_counts"].copy()
    b0_mut_te = data["b0_preds"].copy()
    vid_mut_te[te_idx] = 12345.0
    wifi_mut_te[te_idx] = -42.0
    gt_mut_te[te_idx, :2] = np.array([500.0, 1.0])
    b0_mut_te[te_idx, :2] = np.array([300.0, 300.0])

    res_te, _, models_te = run_m22_experiment(
        b0_preds=b0_mut_te,
        gt_counts=gt_mut_te,
        video_features=vid_mut_te,
        wifi_norm_features=wifi_mut_te,
        loss_type=loss_type,
        reg_grid=(1e-4, 1e-2, 1.0, 10.0),
        seed=0,
        run_spatial_perm=False,
    )
    assert res_base["selected_reg"] == res_te["selected_reg"]
    for ctrl in LEARNED_CONTROLS:
        assert models_base[ctrl].reg == models_te[ctrl].reg
        assert np.array_equal(models_base[ctrl].weights, models_te[ctrl].weights)
        assert models_base[ctrl].bias == models_te[ctrl].bias
        assert np.array_equal(models_base[ctrl].scaler.mean, models_te[ctrl].scaler.mean)
        assert np.array_equal(models_base[ctrl].scaler.std, models_te[ctrl].scaler.std)
    # Sanity: guard indices are untouched too (mutating train wouldn't apply here; test changed)
    assert res_base["controls"]["wifi_only_spatial_share"]["test"]["D"] != (
        res_te["controls"]["wifi_only_spatial_share"]["test"]["D"]
    )
    assert len(tr_idx) == 1216


# ---------------------------------------------------------------------------
# 3. Signal recovery sanity test & spatial permutation degradation
# ---------------------------------------------------------------------------
def test_signal_recovery_and_spatial_permutation_degradation() -> None:
    data = _make_synthetic_dataset(seed=123, inject_zero_mass=True)
    results, _, _ = run_m22_experiment(
        b0_preds=data["b0_preds"],
        gt_counts=data["gt_counts"],
        video_features=data["video_features"],
        wifi_norm_features=data["wifi_norm"],
        loss_type="weighted_l1",
        reg_grid=(1e-4, 1e-3, 1e-2, 1e-1, 1.0),
        seed=0,
        run_spatial_perm=True,
        n_spatial_perms=5,
    )

    d_const = results["controls"]["train_const_share"]["test"]["D"]
    d_wifi = results["controls"]["wifi_only_spatial_share"]["test"]["D"]
    d_joint = results["controls"]["video_plus_norm_wifi_share"]["test"]["D"]
    assert d_wifi < d_const * 0.75, f"Expected WiFi share model to beat const: {d_wifi} vs {d_const}"
    assert d_joint < d_const * 0.75, f"Expected joint model to beat const: {d_joint} vs {d_const}"

    for ctrl in WIFI_CONTROLS:
        perm_info = results["perturbations"]["spatial_perm"]["summary"][ctrl]
        assert perm_info["mean_delta_D"] > 0.5, (
            f"Expected spatial permutation to degrade {ctrl}, got delta_D={perm_info['mean_delta_D']}"
        )
        assert perm_info["max_conservation_err"] < 1e-5

    for ctrl in LEARNED_CONTROLS:
        assert results["model_summaries"][ctrl]["converged"] is True, (
            f"Expected {ctrl} to converge cleanly under default maxiter"
        )


# ---------------------------------------------------------------------------
# 4. End-to-end CLI test, loaders (HDF5/scipy/dir/split), and reproducibility
# ---------------------------------------------------------------------------
def _make_raw_140x80_from_grid(grid_7x4: np.ndarray) -> np.ndarray:
    """Expand (T, 7, 4) cell sums uniformly into (T, 140, 80) maps whose 20x20 block sum matches."""
    per_px = grid_7x4 / (20.0 * 20.0)
    return np.repeat(np.repeat(per_px, 20, axis=1), 20, axis=2).astype(np.float32)


def test_loaders_formats_and_cli_end_to_end_reproducible(tmp_path: Path) -> None:
    data = _make_synthetic_dataset(seed=99, inject_zero_mass=True)
    tr_idx, va_idx, te_idx = get_protocol_b_splits()

    # 1. gt_counts.mat in both scipy and HDF5 v7.3 formats
    gt_scipy_path = tmp_path / "gt_counts.mat"
    gt_h5_path = tmp_path / "gt_counts_v73.mat"
    _write_gt_mat(gt_scipy_path, data["gt_counts"], use_h5=False)
    _write_gt_mat(gt_h5_path, data["gt_counts"], use_h5=True)
    assert np.allclose(load_gt_counts(gt_scipy_path), data["gt_counts"])
    assert np.allclose(load_gt_counts(gt_h5_path), data["gt_counts"])

    # 2. WiFi maps in HDF5 v7.3 (140x80) and perturbed .npy (28)
    raw_140x80 = _make_raw_140x80_from_grid(data["raw_grid"])
    assert raw_140x80.shape == (TOTAL_TIMESTEPS, WIFI_RAW_H, WIFI_RAW_W)
    wifi_h5_path = tmp_path / "des_maps.mat"
    _write_h5_wifi_mat(wifi_h5_path, raw_140x80, key="des_maps")
    grid_loaded, norm_loaded = load_wifi_spatial_features(wifi_h5_path)
    assert grid_loaded.shape == (TOTAL_TIMESTEPS, WIFI_SPATIAL_DIM)
    assert np.allclose(norm_loaded, data["wifi_norm"], atol=1e-5)

    pert_path = tmp_path / "pert_asle2.npy"
    np.save(str(pert_path), data["pert_wifi_norm"])

    # 3. Video features (.npz) and directory of full .pt masks
    vid_feat_npz = tmp_path / "video_features.npz"
    np.savez(str(vid_feat_npz), features=data["video_features"])
    assert np.allclose(load_video_features(vid_feat_npz), data["video_features"])

    vid_dir = tmp_path / "fg_dir"
    vid_dir.mkdir()
    for cam_id in (3, 5, 4):
        masks = torch.zeros((TOTAL_TIMESTEPS, 1, 4, 4), dtype=torch.float32)
        masks[:, 0, 0, 0] = 1.0  # 1/16 foreground fraction
        torch.save(masks, vid_dir / f"fg_video{cam_id}_full.pt")
    dir_feats = load_video_features(vid_dir)
    assert dir_feats.shape == (TOTAL_TIMESTEPS, 3)
    assert np.allclose(dir_feats, 1.0 / 16.0)

    # 4. B0 predictions loader formats: (a) dir of train/val/test.npz, (b) split-keyed npz, (c) full npz
    b0_dir = tmp_path / "b0_dir"
    b0_dir.mkdir()
    for name, idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        np.savez(str(b0_dir / f"{name}.npz"), preds=data["b0_preds"][idx], indices=idx)
    b0_split_npz = tmp_path / "b0_split.npz"
    np.savez(
        str(b0_split_npz),
        train_preds=data["b0_preds"][tr_idx],
        train_indices=tr_idx,
        val_preds=data["b0_preds"][va_idx],
        val_indices=va_idx,
        test_preds=data["b0_preds"][te_idx],
        test_indices=te_idx,
    )
    b0_full_npz = tmp_path / "b0_full.npz"
    np.savez(
        str(b0_full_npz),
        preds=data["b0_preds"],
        indices=np.arange(TOTAL_TIMESTEPS, dtype=np.int64),
    )
    for src_p in (b0_dir, b0_split_npz, b0_full_npz):
        loaded_b0 = load_predictions_array(src_p, tr_idx, va_idx, te_idx)
        for idx in (tr_idx, va_idx, te_idx):
            assert np.allclose(loaded_b0[idx], data["b0_preds"][idx])

    # Frozen visible 3-zone predictions
    video_preds_npz = tmp_path / "video_preds.npz"
    np.savez(str(video_preds_npz), preds=data["video_preds"])

    # 5. End-to-end CLI run twice -> identical outputs
    out_dir_1 = tmp_path / "run1"
    out_dir_2 = tmp_path / "run2"
    base_cmd = [
        sys.executable,
        str(CLI_SCRIPT),
        "--b0-preds-npz",
        str(b0_dir),
        "--video-preds-npz",
        str(video_preds_npz),
        "--video-features-path",
        str(vid_feat_npz),
        "--wifi-map-path",
        str(wifi_h5_path),
        "--gt-path",
        str(gt_scipy_path),
        "--loss-type",
        "weighted_l1",
        "--reg-grid",
        "1e-4,1e-3,1e-2,1e-1,1.0,10.0",
        "--perturbed-wifi-paths",
        f"asle2={pert_path}",
        "--seed",
        "42",
    ]
    subprocess.run(base_cmd + ["--output-dir", str(out_dir_1)], cwd=str(REPO_ROOT), check=True)
    subprocess.run(base_cmd + ["--output-dir", str(out_dir_2)], cwd=str(REPO_ROOT), check=True)

    json_1 = json.loads((out_dir_1 / "m22_results.json").read_text(encoding="utf-8"))
    json_2 = json.loads((out_dir_2 / "m22_results.json").read_text(encoding="utf-8"))
    assert json_1 == json_2

    assert json_1["seed"] == 42
    assert json_1["split_protocol"] == "contiguous_guard"
    assert json_1["evaluation_type"] == "real_gt"
    assert isinstance(json_1["git_commit"], str) and len(json_1["git_commit"]) >= 7
    assert json_1["video_preds_source"] == str(video_preds_npz)
    assert set(json_1["controls"].keys()) == set(CONTROL_NAMES)
    assert set(json_1["selected_reg"].keys()) == set(LEARNED_CONTROLS)
    assert "low_mass_error" in json_1["stratified_test"]
    assert "high_mass_error" in json_1["stratified_test"]
    assert "asle2" in json_1["perturbations"]["external"]
    assert json_1["perturbations"]["spatial_perm"]["n_perms"] == 5

    with np.load(str(out_dir_1 / "m22_preds.npz"), allow_pickle=False) as z1, np.load(
        str(out_dir_2 / "m22_preds.npz"), allow_pickle=False
    ) as z2:
        assert z1["preds"].shape == (532, 5)
        assert z1["targets"].shape == (532, 5)
        assert z1["indices"].shape == (532,)
        assert np.array_equal(z1["indices"], te_idx)
        for ctrl in CONTROL_NAMES:
            assert z1[f"preds_{ctrl}"].shape == (532, 5)
            assert np.array_equal(z1[f"preds_{ctrl}"], z2[f"preds_{ctrl}"])
        assert np.array_equal(z1["preds"], z2["preds"])
        assert "pert_ext_asle2_wifi_only_spatial_share" in z1
        assert "pert_spatial_perm_0_wifi_only_spatial_share" in z1


# ---------------------------------------------------------------------------
# 5. Regression tests for Codex R1 P1 findings
# ---------------------------------------------------------------------------
def test_video_foreground_loader_rejects_raw_rgb_and_unseen_cameras(tmp_path: Path) -> None:
    data = _make_synthetic_dataset(seed=21, inject_zero_mass=False)

    # Raw RGB prefixes (orig / roi / crop) must be rejected with ValueError
    for bad_prefix in ("orig", "roi", "crop"):
        rgb_dir = tmp_path / f"rgb_{bad_prefix}"
        rgb_dir.mkdir()
        for cam_id in (3, 5, 4):
            frames = torch.full((TOTAL_TIMESTEPS, 3, 4, 4), 128.0, dtype=torch.float32)
            torch.save(frames, rgb_dir / f"{bad_prefix}_video{cam_id}_full.pt")
        with pytest.raises(ValueError, match="raw RGB"):
            load_video_features(rgb_dir)

    # Valid fgm directory for [3, 5, 4] loads exact per-camera foreground fractions
    fgm_dir = tmp_path / "fgm_valid"
    fgm_dir.mkdir()
    expected_fracs = {3: 1.0 / 16.0, 5: 2.0 / 16.0, 4: 3.0 / 16.0}
    for cam_id, k_on in ((3, 1), (5, 2), (4, 3)):
        masks = torch.zeros((TOTAL_TIMESTEPS, 1, 4, 4), dtype=torch.float32)
        masks[:, 0, 0, :k_on] = 1.0
        torch.save(masks, fgm_dir / f"fgm_video{cam_id}_full.pt")
    loaded_fgm = load_video_features(fgm_dir, video_list=(3, 5, 4, 2, 1))
    assert loaded_fgm.shape == (TOTAL_TIMESTEPS, 3)
    for col_i, cam_id in enumerate((3, 5, 4)):
        assert np.allclose(loaded_fgm[:, col_i], expected_fracs[cam_id])

    # Explicitly named foreground mask directory (e.g. 5-foregroundmask) without fg_ prefix
    fg_named_dir = tmp_path / "5-foregroundmask"
    fg_named_dir.mkdir()
    for cam_id, k_on in ((3, 4), (5, 1), (4, 2)):
        masks = torch.zeros((TOTAL_TIMESTEPS, 4, 4), dtype=torch.uint8)
        masks[:, 0, :k_on] = 255
        torch.save(masks, fg_named_dir / f"video{cam_id}_mask.pt")
    loaded_named = load_video_features(fg_named_dir, video_list=(3, 5, 4, 2, 1))
    assert np.allclose(loaded_named[:, 0], 4.0 / 16.0)
    assert np.allclose(loaded_named[:, 1], 1.0 / 16.0)
    assert np.allclose(loaded_named[:, 2], 2.0 / 16.0)

    # Unseen cameras or duplicates in video_list must be rejected in loader and experiment
    for bad_list in ((1, 2, 3, 4, 5), (3, 5, 1, 2, 4), (3, 5, 2, 4, 1), (3, 3, 4, 2, 1)):
        with pytest.raises(ValueError, match="visible cameras"):
            load_video_features(fgm_dir, video_list=bad_list)
        with pytest.raises(ValueError, match="visible cameras"):
            run_m22_experiment(
                b0_preds=data["b0_preds"],
                gt_counts=data["gt_counts"],
                video_features=data["video_features"],
                wifi_norm_features=data["wifi_norm"],
                video_list=bad_list,
                run_spatial_perm=False,
            )

    # Reordered valid seen set [3, 4, 5, 2, 1] keeps seen_zone_indices & seen_cameras consistent
    reordered_feats = load_video_features(fgm_dir, video_list=(3, 4, 5, 2, 1))
    assert np.allclose(reordered_feats[:, 0], expected_fracs[3])
    assert np.allclose(reordered_feats[:, 1], expected_fracs[4])
    assert np.allclose(reordered_feats[:, 2], expected_fracs[5])
    res_reord, npz_reord, _ = run_m22_experiment(
        b0_preds=data["b0_preds"],
        gt_counts=data["gt_counts"],
        video_features=reordered_feats,
        wifi_norm_features=data["wifi_norm"],
        video_list=(3, 4, 5, 2, 1),
        run_spatial_perm=False,
    )
    assert res_reord["seen_zone_indices"] == [2, 3, 4]
    assert np.array_equal(npz_reord["seen_cameras"], np.array([3, 4, 5], dtype=np.int64))


def test_explicit_video_preds_val_test_only_api_and_cli(tmp_path: Path) -> None:
    data = _make_synthetic_dataset(seed=33, inject_zero_mass=True)
    tr_idx, va_idx, te_idx = get_protocol_b_splits()

    # Build explicit video_preds with NaN in unseen zones S1/S2 to verify only S3/S4/S5 are used
    vp_seen_only = data["video_preds"].copy()
    vp_seen_only[:, :2] = np.nan

    # Format A: directory with ONLY val.npz and test.npz (NO train.npz, matching eval_offline.py)
    vp_dir = tmp_path / "video_preds_vt_dir"
    vp_dir.mkdir()
    np.savez(str(vp_dir / "val.npz"), preds=vp_seen_only[va_idx], indices=va_idx)
    np.savez(str(vp_dir / "test.npz"), preds=vp_seen_only[te_idx], indices=te_idx)

    # Format B: single .npz with ONLY val_preds and test_preds (NO train_preds)
    vp_npz = tmp_path / "video_preds_vt.npz"
    np.savez(
        str(vp_npz),
        val_preds=vp_seen_only[va_idx],
        val_indices=va_idx,
        test_preds=vp_seen_only[te_idx],
        test_indices=te_idx,
    )

    for src in (vp_dir, vp_npz):
        loaded_vp = load_predictions_array(
            src,
            tr_idx,
            va_idx,
            te_idx,
            required_cols=(2, 3, 4),
            required_splits=("val", "test"),
        )
        assert np.allclose(loaded_vp[va_idx, 2:5], data["video_preds"][va_idx, 2:5])
        assert np.allclose(loaded_vp[te_idx, 2:5], data["video_preds"][te_idx, 2:5])
        res, npz_out, _ = run_m22_experiment(
            b0_preds=data["b0_preds"],
            gt_counts=data["gt_counts"],
            video_features=data["video_features"],
            wifi_norm_features=data["wifi_norm"],
            video_preds=loaded_vp,
            video_preds_source=str(src),
            run_spatial_perm=False,
        )
        for split in ("val", "test"):
            u_vals = [res["controls"][c][split]["U"] for c in CONTROL_NAMES]
            tot_vals = [res["controls"][c][split]["total_mae"] for c in CONTROL_NAMES]
            for c in CONTROL_NAMES:
                assert res["controls"][c][split]["max_conservation_err"] < 1e-5
            assert max(u_vals) - min(u_vals) < 1e-5
            assert max(tot_vals) - min(tot_vals) < 1e-5
        # Verify test S3/S4/S5 come from explicit video_preds rather than B0
        assert np.allclose(npz_out["preds"][:, 2:5], data["video_preds"][te_idx, 2:5])
        assert not np.allclose(npz_out["preds"][:, 2:5], data["b0_preds"][te_idx, 2:5])

    # End-to-end CLI with val/test-only directory for --video-preds-npz
    b0_full_npz = tmp_path / "b0_full.npz"
    np.savez(str(b0_full_npz), preds=data["b0_preds"])
    vid_feat_npy = tmp_path / "vid_feat.npy"
    np.save(str(vid_feat_npy), data["video_features"])
    wifi_npy = tmp_path / "wifi_norm.npy"
    np.save(str(wifi_npy), data["wifi_norm"])
    gt_path = tmp_path / "gt_counts.mat"
    _write_gt_mat(gt_path, data["gt_counts"], use_h5=False)
    out_dir = tmp_path / "cli_vt"

    subprocess.run(
        [
            sys.executable,
            str(CLI_SCRIPT),
            "--b0-preds-npz",
            str(b0_full_npz),
            "--video-preds-npz",
            str(vp_dir),
            "--video-features-path",
            str(vid_feat_npy),
            "--wifi-map-path",
            str(wifi_npy),
            "--gt-path",
            str(gt_path),
            "--no-run-spatial-perm",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(REPO_ROOT),
        check=True,
    )
    cli_res = json.loads((out_dir / "m22_results.json").read_text(encoding="utf-8"))
    assert cli_res["video_preds_source"] == str(vp_dir)
    assert cli_res["conservation"]["test_max_conservation_err"] < 1e-5
    assert cli_res["conservation"]["test_total_mae_variance"] < 1e-5
    with np.load(str(out_dir / "m22_preds.npz"), allow_pickle=False) as z:
        assert np.allclose(z["preds"][:, 2:5], data["video_preds"][te_idx, 2:5])
