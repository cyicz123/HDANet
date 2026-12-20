"""Self-contained CPU contract tests for M14 / A_2 shared sliding-window noise placebo."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.io as scio

from src.data.fusion_datamodule import (
    BLOCK_SIZE,
    NUM_BLOCKS,
    TOTAL_TIMESTEPS,
    blocks_to_indices,
    get_protocol_b_splits,
    load_split_indices,
)
from src.pilots.m14_noise_placebo import (
    _fit_predict_knn_5zone,
    compute_shared_second_stats,
    compute_verdict,
    generate_paired_noise_streams,
    generate_sliding_window_noise,
    load_gt_counts,
    load_real_wifi_features,
    load_visual_features,
    load_visual_features_with_mode,
    run_m14_suite,
    run_single_experiment,
    standardize_by_train,
    summarize_paired_deltas,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_SCRIPT = REPO_ROOT / "scripts" / "run_m14_noise_placebo.py"


def _make_15v15_block_split(
    train_blocks: list[int],
    test_blocks: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    assert len(train_blocks) == 15 and len(test_blocks) == 15
    assert set(train_blocks) | set(test_blocks) == set(range(NUM_BLOCKS))
    tr_idx = blocks_to_indices(train_blocks, BLOCK_SIZE)
    te_idx = blocks_to_indices(test_blocks, BLOCK_SIZE)
    return tr_idx, te_idx


def _write_split_mat_v73(path: Path, train_idx: np.ndarray, test_idx: np.ndarray) -> None:
    """Write HDF5 v7.3 trainidx15rand.mat honoring fusion_datamodule.load_split_indices swap."""
    # load_split_indices reads raw_train=f["trainidx"].T, raw_test=f["testidx"].T,
    # then swaps: trainidx, testidx = raw_test, raw_train.
    with h5py.File(str(path), "w") as f:
        f.create_dataset("trainidx", data=test_idx.reshape(1, -1).T.astype(np.float64))
        f.create_dataset("testidx", data=train_idx.reshape(1, -1).T.astype(np.float64))


def _write_synthetic_dataset(
    tmp_path: Path,
    train_blocks: list[int] | None = None,
    test_blocks: list[int] | None = None,
) -> dict[str, Path]:
    if train_blocks is None or test_blocks is None:
        # Alternating 15-vs-15 layout (test starts at block 0) -> exact 72.46% / 98.51%
        train_blocks = list(range(1, NUM_BLOCKS, 2))
        test_blocks = list(range(0, NUM_BLOCKS, 2))

    tr_idx, te_idx = _make_15v15_block_split(train_blocks, test_blocks)
    rng = np.random.default_rng(2025)

    t = np.arange(TOTAL_TIMESTEPS, dtype=np.float64)
    # Smooth underlying crowd count signal + slight noise
    s1 = np.round(5.0 + 4.0 * np.sin(2.0 * np.pi * t / 400.0) + rng.normal(0, 0.5, TOTAL_TIMESTEPS))
    s2 = np.round(6.0 + 3.0 * np.cos(2.0 * np.pi * t / 300.0) + rng.normal(0, 0.5, TOTAL_TIMESTEPS))
    s3 = np.round(4.0 + 2.0 * np.sin(2.0 * np.pi * t / 250.0) + rng.normal(0, 0.4, TOTAL_TIMESTEPS))
    s4 = np.round(3.0 + 2.0 * np.cos(2.0 * np.pi * t / 500.0) + rng.normal(0, 0.4, TOTAL_TIMESTEPS))
    s5 = np.round(5.0 + 3.0 * np.sin(2.0 * np.pi * t / 600.0) + rng.normal(0, 0.4, TOTAL_TIMESTEPS))
    zones = np.maximum(0.0, np.stack([s1, s2, s3, s4, s5], axis=1))
    gt_6 = np.concatenate([zones, zones.sum(axis=1, keepdims=True)], axis=1)

    gt_path = tmp_path / "gt_counts.mat"
    scio.savemat(str(gt_path), {"gt_counts": gt_6})

    split_path = tmp_path / "trainidx15rand.mat"
    _write_split_mat_v73(split_path, tr_idx, te_idx)

    # Synthetic 3-camera foreground fraction (V3, V4, V5)
    vis_fg = np.clip(0.05 + 0.01 * zones[:, [2, 3, 4]] + rng.normal(0, 0.005, (TOTAL_TIMESTEPS, 3)), 0.0, 1.0)
    vis_path = tmp_path / "vis_features.npz"
    np.savez(str(vis_path), features=vis_fg)

    # Synthetic real WiFi (2280, 140, 80) HDF5 .mat file (MATLAB v7.3 layout: (80, 140, 2280))
    wifi_small = np.abs(rng.normal(0.0, 1.0, (TOTAL_TIMESTEPS, 7, 4))) + 0.2 * zones[:, :1, None]
    wifi_full = np.repeat(np.repeat(wifi_small, 20, axis=1), 20, axis=2) / 400.0
    wifi_path = tmp_path / "real_wifi_sw60.mat"
    with h5py.File(str(wifi_path), "w") as f:
        f.create_dataset("des_maps", data=np.transpose(wifi_full.astype(np.float32)))

    return {
        "gt_path": gt_path,
        "split_mat_path": split_path,
        "vis_features_path": vis_path,
        "real_wifi_path": wifi_path,
    }


# ---------------------------------------------------------------------------
# 1. Full-timeline no-reset & exact marginal variance contract
# ---------------------------------------------------------------------------
def test_sliding_window_no_padding_and_unit_variance() -> None:
    window_k = 60
    noise_dim = 32
    rng = np.random.default_rng(12345)
    z_ext = rng.standard_normal((TOTAL_TIMESTEPS + window_k - 1, noise_dim))
    x_noise = generate_sliding_window_noise(z_ext, window_k=window_k)

    assert x_noise.shape == (TOTAL_TIMESTEPS, noise_dim)
    scale = 1.0 / np.sqrt(float(window_k))
    for t in (0, 1, 29, 59, 60, 1140, TOTAL_TIMESTEPS - 1):
        expected = scale * np.sum(z_ext[t : t + window_k], axis=0)
        np.testing.assert_allclose(x_noise[t], expected, atol=1e-12, rtol=1e-12)

    # K=1 exact identity
    z_k1 = rng.standard_normal((TOTAL_TIMESTEPS, noise_dim))
    x_k1 = generate_sliding_window_noise(z_k1, window_k=1)
    assert np.array_equal(x_k1, z_k1)

    # Monte Carlo marginal variance check at boundary t=0 and interior t=100 (no edge attenuation)
    n_mc = 4000
    t_len = 120
    samples_t0 = np.empty((n_mc, 8), dtype=np.float64)
    samples_t100 = np.empty((n_mc, 8), dtype=np.float64)
    for i in range(n_mc):
        z = rng.standard_normal((t_len + window_k - 1, 8))
        x = generate_sliding_window_noise(z, window_k=window_k)
        samples_t0[i] = x[0]
        samples_t100[i] = x[100]

    var_t0 = np.var(samples_t0, axis=0)
    var_t100 = np.var(samples_t100, axis=0)
    # Standard error of sample variance for N(0,1) is sqrt(2 / n_mc) ~= 0.0224
    assert np.all(np.abs(var_t0 - 1.0) < 0.12), f"Edge variance attenuated at t=0: {var_t0}"
    assert np.all(np.abs(var_t100 - 1.0) < 0.12), f"Interior variance off at t=100: {var_t100}"


# ---------------------------------------------------------------------------
# 2. Cross-split covariance, shared-second stats, and autocorrelation parity
# ---------------------------------------------------------------------------
def test_cross_split_covariance_and_shared_second_stats() -> None:
    # Protocol B (K=60): strictly 0 shared seconds and 0% train-timestep containment
    pb_tr, _pb_va, pb_te = get_protocol_b_splits()
    stats_b60 = compute_shared_second_stats(pb_tr, pb_te, window_k=60)
    assert stats_b60["max_shared_seconds"] == 0
    assert stats_b60["frac_shared_raw_seconds_pos"] == 0.0
    assert stats_b60["frac_contains_train_timestep"] == 0.0
    assert stats_b60["min_cross_split_gap"] >= BLOCK_SIZE + 1

    # Protocol A (K=60) with alternating 15-vs-15 layout (test at block 0, 2, ..., 28):
    # - 14 test blocks (2..28) follow a train block -> 14 * 59 / 1140 = 72.46% (~72.5%)
    # - Only block 0 lacks a left train neighbor -> 17 non-sharing seconds -> 1123 / 1140 = 98.51% (~98.5%)
    pa_tr_blocks = list(range(1, NUM_BLOCKS, 2))
    pa_te_blocks = list(range(0, NUM_BLOCKS, 2))
    pa_tr, pa_te = _make_15v15_block_split(pa_tr_blocks, pa_te_blocks)
    stats_a60 = compute_shared_second_stats(pa_tr, pa_te, window_k=60)
    assert stats_a60["frac_contains_train_timestep"] == pytest.approx(14 * 59 / 1140, abs=1e-12)
    assert stats_a60["frac_shared_raw_seconds_pos"] == pytest.approx((1140 - 17) / 1140, abs=1e-12)
    assert stats_a60["frac_contains_train_timestep"] == pytest.approx(0.725, abs=1e-3)
    assert stats_a60["frac_shared_raw_seconds_pos"] == pytest.approx(0.985, abs=1e-3)
    assert stats_a60["max_shared_seconds"] == 59

    # Protocol A (K=1): strictly 0 shared seconds and 0% train-timestep containment
    stats_a1 = compute_shared_second_stats(pa_tr, pa_te, window_k=1)
    assert stats_a1["max_shared_seconds"] == 0
    assert stats_a1["frac_shared_raw_seconds_pos"] == 0.0
    assert stats_a1["frac_contains_train_timestep"] == 0.0

    # Monte Carlo empirical cross-split covariance verification:
    # Use adjacent boundary pair: t_tr = 75, t_te = 76 (m = 59) and t_te_far = 105 (m = 30)
    # and Protocol B separated pair: t_tr = 75, t_te_b = 152 (m = 0)
    window_k = 60
    n_mc = 1000
    d_mc = 16
    ext_len = 220 + window_k - 1
    rng = np.random.default_rng(77)

    s_tr = np.empty((n_mc, d_mc))
    s_te_m59 = np.empty((n_mc, d_mc))
    s_te_m30 = np.empty((n_mc, d_mc))
    s_te_m0 = np.empty((n_mc, d_mc))
    s_tr_lag10 = np.empty((n_mc, d_mc))
    i_tr = np.empty((n_mc, d_mc))
    i_tr_lag10 = np.empty((n_mc, d_mc))
    i_te_m59 = np.empty((n_mc, d_mc))

    for i in range(n_mc):
        x_sh = generate_sliding_window_noise(rng.standard_normal((ext_len, d_mc)), window_k)
        x_it = generate_sliding_window_noise(rng.standard_normal((ext_len, d_mc)), window_k)
        x_ie = generate_sliding_window_noise(rng.standard_normal((ext_len, d_mc)), window_k)
        s_tr[i] = x_sh[75]
        s_tr_lag10[i] = x_sh[85]
        s_te_m59[i] = x_sh[76]
        s_te_m30[i] = x_sh[105]
        s_te_m0[i] = x_sh[152]
        i_tr[i] = x_it[75]
        i_tr_lag10[i] = x_it[85]
        i_te_m59[i] = x_ie[76]

    cov_m59 = float(np.mean(s_tr * s_te_m59))
    cov_m30 = float(np.mean(s_tr * s_te_m30))
    cov_m0 = float(np.mean(s_tr * s_te_m0))
    cov_indep_m59 = float(np.mean(i_tr * i_te_m59))
    ac_shared_lag10 = float(np.mean(s_tr * s_tr_lag10))
    ac_indep_lag10 = float(np.mean(i_tr * i_tr_lag10))

    assert cov_m59 == pytest.approx(59.0 / 60.0, abs=0.05)
    assert cov_m30 == pytest.approx(30.0 / 60.0, abs=0.05)
    assert abs(cov_m0) < 0.05
    assert abs(cov_indep_m59) < 0.05
    assert ac_shared_lag10 == pytest.approx(50.0 / 60.0, abs=0.05)
    assert ac_indep_lag10 == pytest.approx(50.0 / 60.0, abs=0.05)

    # Check if real ADCA trainidx15rand.mat happens to be present; if so verify exact audited values
    real_split = REPO_ROOT / "data" / "adca" / "trainidx15rand.mat"
    if real_split.is_file():
        r_tr, r_te = load_split_indices(str(real_split))
        r_stats = compute_shared_second_stats(r_tr, r_te, window_k=60)
        assert r_stats["frac_contains_train_timestep"] == pytest.approx(0.725, abs=0.005)
        assert r_stats["frac_shared_raw_seconds_pos"] == pytest.approx(0.985, abs=0.005)


# ---------------------------------------------------------------------------
# 3. Deterministic reproducibility, label-independence, and 5-NN commutativity
# ---------------------------------------------------------------------------
def test_reproducibility_label_independence_and_knn_commutativity(tmp_path: Path) -> None:
    paths = _write_synthetic_dataset(tmp_path)
    gt_6 = load_gt_counts(paths["gt_path"])
    vis_6 = load_visual_features(paths["vis_features_path"])
    wifi_28 = load_real_wifi_features(paths["real_wifi_path"])
    tr_idx, te_idx = load_split_indices(str(paths["split_mat_path"]))
    va_idx = np.empty(0, dtype=np.int64)

    # Label-independence of noise streams
    n1 = generate_paired_noise_streams(seed=7, total_timesteps=TOTAL_TIMESTEPS, window_k=60, noise_dim=32)
    n2 = generate_paired_noise_streams(seed=7, total_timesteps=TOTAL_TIMESTEPS, window_k=60, noise_dim=32)
    for a, b in zip(n1, n2):
        assert np.array_equal(a, b)

    # Mutating gt_counts arbitrarily must not change generated noise streams or single-seed noise features
    gt_mut = gt_6.copy()
    gt_mut[:, :5] = gt_mut[:, :5] * 3.0 + 17.0
    gt_mut[:, 5] = gt_mut[:, :5].sum(axis=1)

    rep1, arr1 = run_single_experiment(
        name="proto_a_k60",
        split_protocol="legacy_swap",
        window_k=60,
        train_idx=tr_idx,
        val_idx=va_idx,
        test_idx=te_idx,
        gt_counts_6=gt_6,
        vis_features_6=vis_6,
        real_wifi_28=wifi_28,
        seeds=[0, 1, 2],
    )
    rep2, arr2 = run_single_experiment(
        name="proto_a_k60",
        split_protocol="legacy_swap",
        window_k=60,
        train_idx=tr_idx,
        val_idx=va_idx,
        test_idx=te_idx,
        gt_counts_6=gt_mut,
        vis_features_6=vis_6,
        real_wifi_28=wifi_28,
        seeds=[0, 1, 2],
    )
    # Scaling + shifting all labels linearly shifts 5-NN predictions identically, proving neighbors didn't change
    np.testing.assert_allclose(
        arr2["preds_shared_seeds"],
        arr1["preds_shared_seeds"] * 3.0 + 17.0,
        atol=1e-10,
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        arr2["preds_indep_seeds"],
        arr1["preds_indep_seeds"] * 3.0 + 17.0,
        atol=1e-10,
        rtol=1e-10,
    )

    # Bit-identical rerun with same inputs
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    res_a = run_m14_suite(
        gt_path=paths["gt_path"],
        split_mat_path=paths["split_mat_path"],
        vis_features_path=paths["vis_features_path"],
        real_wifi_path=paths["real_wifi_path"],
        output_dir=out_a,
        n_seeds=3,
    )
    res_b = run_m14_suite(
        gt_path=paths["gt_path"],
        split_mat_path=paths["split_mat_path"],
        vis_features_path=paths["vis_features_path"],
        real_wifi_path=paths["real_wifi_path"],
        output_dir=out_b,
        n_seeds=3,
    )
    assert res_a["experiments"]["proto_a_k60"]["results"] == res_b["experiments"]["proto_a_k60"]["results"]
    with np.load(out_a / "m14_preds.npz") as za, np.load(out_b / "m14_preds.npz") as zb:
        assert np.array_equal(za["preds"], zb["preds"])
        assert np.array_equal(za["preds_indep"], zb["preds_indep"])

    # Verify pure-NumPy/SciPy 5-NN matches brute-force reference & linear commutativity holds
    vis_tr_std, vis_te_std = standardize_by_train(vis_6[tr_idx], vis_6[te_idx])
    p_5 = _fit_predict_knn_5zone(vis_tr_std, gt_6[tr_idx, :5], vis_te_std, k_neighbors=5)
    p_s12 = _fit_predict_knn_5zone(
        vis_tr_std, (gt_6[tr_idx, 0] + gt_6[tr_idx, 1])[:, None], vis_te_std, k_neighbors=5
    ).squeeze(1)
    p_tot = _fit_predict_knn_5zone(vis_tr_std, gt_6[tr_idx, 5:6], vis_te_std, k_neighbors=5).squeeze(1)
    np.testing.assert_allclose(p_5[:, 0] + p_5[:, 1], p_s12, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(p_5.sum(axis=1), p_tot, atol=1e-12, rtol=1e-12)

    # Brute-force reference check on a small slice (including explicit distance ties)
    rng_bf = np.random.default_rng(99)
    x_tr_bf = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [5.0, 5.0]])
    y_tr_bf = rng_bf.integers(0, 10, size=(6, 5)).astype(np.float64)
    x_te_bf = np.array([[0.0, 0.0], [0.5, 0.5], [4.0, 4.0]])
    dists_bf = np.sqrt(np.sum((x_te_bf[:, None, :] - x_tr_bf[None, :, :]) ** 2, axis=-1))
    nn_bf = np.argsort(dists_bf, axis=1, kind="mergesort")[:, :5]
    expected_bf = np.mean(y_tr_bf[nn_bf], axis=1)
    actual_bf = _fit_predict_knn_5zone(x_tr_bf, y_tr_bf, x_te_bf, k_neighbors=5)
    np.testing.assert_allclose(actual_bf, expected_bf, atol=1e-12, rtol=1e-12)

    # Audit AST of M14 module and CLI script to guarantee zero sklearn imports anywhere
    import ast

    allowed_third_party = {"h5py", "numpy", "scipy", "torch", "PIL", "src"}
    for src_file in (REPO_ROOT / "src" / "pilots" / "m14_noise_placebo.py", CLI_SCRIPT):
        tree = ast.parse(src_file.read_text(encoding="utf-8"), filename=str(src_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top != "sklearn", f"Unexpected sklearn import in {src_file}"
                    assert top in sys.stdlib_module_names or top in allowed_third_party, (
                        f"Undeclared import '{top}' in {src_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top != "sklearn", f"Unexpected sklearn import in {src_file}"
                assert top in sys.stdlib_module_names or top in allowed_third_party, (
                    f"Undeclared import '{top}' in {src_file}"
                )

    # Degenerate all-zero Wilcoxon must not crash
    zero_summary = summarize_paired_deltas(np.ones(10), np.ones(10))
    assert zero_summary["wilcoxon_two_sided"]["pvalue"] == 1.0
    assert zero_summary["wilcoxon_two_sided"]["degenerate_all_zero"] is True
    assert zero_summary["wilcoxon_greater"]["pvalue"] == 1.0


# ---------------------------------------------------------------------------
# 4. End-to-end CLI test + JSON / NPZ schema + verdict logic
# ---------------------------------------------------------------------------
def test_end_to_end_cli_and_output_contract(tmp_path: Path) -> None:
    paths = _write_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "cli_out"

    cmd = [
        sys.executable,
        str(CLI_SCRIPT),
        "--gt-path",
        str(paths["gt_path"]),
        "--split-mat-path",
        str(paths["split_mat_path"]),
        "--vis-features-path",
        str(paths["vis_features_path"]),
        "--real-wifi-path",
        str(paths["real_wifi_path"]),
        "--noise-dim",
        "32",
        "--alpha-noise",
        "1.0",
        "--k-neighbors",
        "5",
        "--n-seeds",
        "6",
        "--seed-offset",
        "0",
        "--output-dir",
        str(out_dir),
    ]
    proc = subprocess.run(cmd, cwd=str(tmp_path), capture_output=True, text=True, check=True)
    stdout_summary = json.loads(proc.stdout)
    assert stdout_summary["evaluation_type"] == "real_gt"
    assert stdout_summary["verdict"] in ("GREEN", "YELLOW", "RED")

    results_path = out_dir / "m14_results.json"
    assert results_path.is_file()
    data = json.loads(results_path.read_text(encoding="utf-8"))

    assert data["evaluation_type"] == "real_gt"
    assert data["split_protocol"] == "multi_protocol:legacy_swap+contiguous_guard"
    assert len(data["git_commit"]) == 40
    assert data["seed"] == 0
    assert data["seeds"] == [0, 1, 2, 3, 4, 5]
    assert data["config"]["vis_feature_mode"] == "preextracted_fg_frac_plus_computed_diff1"
    assert stdout_summary["vis_feature_mode"] == "preextracted_fg_frac_plus_computed_diff1"
    assert set(data["experiments"].keys()) == {"proto_a_k60", "proto_b_k60", "proto_a_k1"}
    assert data["verdict"]["level"] in ("GREEN", "YELLOW", "RED")

    expected_protos = {
        "proto_a_k60": ("legacy_swap", 60, 1140),
        "proto_b_k60": ("contiguous_guard", 60, 532),
        "proto_a_k1": ("legacy_swap", 1, 1140),
    }
    for exp_name, (proto, k_val, n_te) in expected_protos.items():
        exp = data["experiments"][exp_name]
        assert exp["split_protocol"] == proto
        assert exp["window_k"] == k_val
        assert exp["n_test"] == n_te
        assert exp["references"]["video_only"] is not None
        assert exp["references"]["real_wifi"] is not None
        for tgt in ("s12", "total"):
            res = exp["results"][tgt]
            for field in (
                "median_gain",
                "q25_gain",
                "q75_gain",
                "iqr_gain",
                "mean_gain",
                "std_gain",
                "n_pos",
                "wilcoxon_two_sided",
                "wilcoxon_greater",
            ):
                assert field in res
            assert 0.0 <= res["wilcoxon_two_sided"]["pvalue"] <= 1.0
            assert 0.0 <= res["wilcoxon_greater"]["pvalue"] <= 1.0
        assert len(exp["buckets"]) >= 1
        assert sum(b["count"] for b in exp["buckets"]) == n_te

        npz_path = Path(exp["preds_npz"])
        assert npz_path.is_file()
        with np.load(str(npz_path)) as z:
            assert z["preds"].shape == (n_te, 5)
            assert z["targets"].shape == (n_te, 5)
            assert z["indices"].shape == (n_te,)
            assert z["gt_total_raw"].shape == (n_te,)
            assert z["preds_real_wifi"].shape == (n_te, 5)
            assert np.allclose(z["targets"].sum(axis=1), z["gt_total_raw"])
            assert np.isfinite(z["preds"]).all()

    main_npz = out_dir / "m14_preds.npz"
    assert main_npz.is_file()
    with np.load(str(main_npz)) as z:
        assert z["preds"].shape == (1140, 5)
        assert z["targets"].shape == (1140, 5)
        assert z["indices"].shape == (1140,)

    # Sanity-check verdict classification branches directly
    def _mock_exp(med: float, p_two: float, p_gt: float) -> dict:
        return {
            "results": {
                tgt: {
                    "median_gain": med,
                    "wilcoxon_two_sided": {"pvalue": p_two},
                    "wilcoxon_greater": {"pvalue": p_gt},
                }
                for tgt in ("s12", "total")
            }
        }

    assert (
        compute_verdict(
            {
                "proto_a_k60": _mock_exp(0.5, 1e-4, 5e-5),
                "proto_b_k60": _mock_exp(0.0, 0.8, 0.4),
                "proto_a_k1": _mock_exp(-0.02, 0.6, 0.7),
            }
        )["level"]
        == "GREEN"
    )
    assert (
        compute_verdict(
            {
                "proto_a_k60": _mock_exp(0.5, 1e-4, 5e-5),
                "proto_b_k60": _mock_exp(0.2, 0.01, 0.005),
                "proto_a_k1": _mock_exp(0.0, 0.9, 0.5),
            }
        )["level"]
        == "RED"
    )
    assert (
        compute_verdict(
            {
                "proto_a_k60": _mock_exp(0.05, 0.2, 0.1),
                "proto_b_k60": _mock_exp(0.0, 0.8, 0.4),
                "proto_a_k1": _mock_exp(0.0, 0.8, 0.4),
            }
        )["level"]
        == "YELLOW"
    )


def test_visual_features_from_foreground_mask_dir(tmp_path: Path) -> None:
    fg_dir = tmp_path / "5-foregroundmask"
    expected_f = np.empty((TOTAL_TIMESTEPS, 3), dtype=np.float64)
    for col, cam in enumerate((3, 4, 5)):
        cam_dir = fg_dir / f"video{cam}"
        cam_dir.mkdir(parents=True)
        masks = np.zeros((TOTAL_TIMESTEPS, 4, 4), dtype=np.uint8)
        for t in range(TOTAL_TIMESTEPS):
            n_on = (t + cam) % 16
            masks.reshape(TOTAL_TIMESTEPS, -1)[t, :n_on] = 255
            expected_f[t, col] = n_on / 16.0
        np.save(str(cam_dir / "masks.npy"), masks)

    expected_df = np.zeros_like(expected_f)
    expected_df[1:] = expected_f[1:] - expected_f[:-1]

    feats, mode = load_visual_features_with_mode(tmp_path)
    assert mode == "foreground_mask_pixel_fraction_plus_diff1"
    assert feats.shape == (TOTAL_TIMESTEPS, 6)
    np.testing.assert_allclose(feats[:, :3], expected_f, atol=1e-12)
    np.testing.assert_allclose(feats[:, 3:], expected_df, atol=1e-12)
    assert np.array_equal(load_visual_features(tmp_path), feats)


def test_visual_features_from_crop_video_pt_dir(tmp_path: Path) -> None:
    import torch

    train_blocks = list(range(1, NUM_BLOCKS, 2))
    test_blocks = list(range(0, NUM_BLOCKS, 2))
    tr_idx, te_idx = _make_15v15_block_split(train_blocks, test_blocks)
    split_path = tmp_path / "trainidx15rand.mat"
    _write_split_mat_v73(split_path, tr_idx, te_idx)

    pt_dir = tmp_path / "imgdata"
    pt_dir.mkdir(parents=True)
    expected_f = np.empty((TOTAL_TIMESTEPS, 3), dtype=np.float64)
    t_vals = np.linspace(0.0, 1.0, TOTAL_TIMESTEPS, dtype=np.float32)
    for col, cam in enumerate((3, 4, 5)):
        full = np.empty((TOTAL_TIMESTEPS, 3, 2, 4), dtype=np.float32)
        for t in range(TOTAL_TIMESTEPS):
            val = float(t_vals[t] + 0.1 * cam)
            full[t] = val
            expected_f[t, col] = val
        torch.save(torch.from_numpy(full[tr_idx]), pt_dir / f"crop_video{cam}_80x160_train.pt")
        torch.save(torch.from_numpy(full[te_idx]), pt_dir / f"crop_video{cam}_80x160_test.pt")

    expected_df = np.zeros_like(expected_f)
    expected_df[1:] = expected_f[1:] - expected_f[:-1]

    feats, mode = load_visual_features_with_mode(pt_dir, split_mat_path=split_path)
    assert mode == "crop_video_mean_intensity_plus_diff1"
    assert feats.shape == (TOTAL_TIMESTEPS, 6)
    np.testing.assert_allclose(feats[:, :3], expected_f, atol=1e-6)
    np.testing.assert_allclose(feats[:, 3:], expected_df, atol=1e-6)
