"""Self-contained CPU contract tests for HDANet M02 (causal bs1 temporal kernels).

Uses only synthetic data inside ``tmp_path`` (no mounted real .mat/video files,
zero ``sklearn`` / ``cv2`` dependencies).
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import hydra
import numpy as np
import pytest
import rootutils
import scipy.io as scio
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import open_dict
from torch import nn

from scripts.eval_m02_lag_and_metrics import (
    build_paired_summary,
    compute_timestamp_aware_lag,
)
from src.data.causal_wifi_datamodule import (
    CausalWifiDataModule,
    PROTOCOL_B_MAX_CAUSAL_K,
    assert_causal_splits_disjoint,
    build_causal_wifi_stack_at,
    compute_indices_sha256,
    filter_causal_train_indices,
)
from src.data.fusion_datamodule import (
    FusionDataModule,
    TOTAL_TIMESTEPS,
    get_protocol_b_splits,
    load_wifi_array,
)
from src.models.components.causal_fusion_net import CausalFusionNet
from src.models.components.causal_temporal_kernel import (
    CausalTemporalKernel,
    VALID_KERNEL_TYPES,
)
from src.models.components.detection_lenet import DetectionLeNet
from src.models.components.detection_resnet import DetectionResNet34
from src.models.fusion_module import FusionLitModule
from src.utils import validate_datamodule_model_contract

ROOT = rootutils.find_root(indicator=".project-root")
BS1_NAME = "des_maps_wifi_fz15_sigma2_bs1.mat"
ALL_K_VALUES = (1, 5, 10, 20, 30)


def _create_synthetic_adca_dir(
    root: Path,
    lag_s: int = 5,
    write_videos: bool = False,
    cameras: Tuple[int, ...] = (3, 5, 4),
) -> Tuple[Path, np.ndarray, np.ndarray]:
    """Build a synthetic ADCA-compatible dataset matching Block 0 HDF5 layout.

    Raw HDF5 ``des_maps`` is written with shape ``(80, 140, 2280)`` ``float64`` so
    :func:`load_wifi_array` transposes it to ``(2280, 1, 140, 80)`` ``float32``
    without flipping. The total spatial sum follows ``wave(t - lag_s)`` so a
    lagged signal yields exact ``peak_lag == -lag_s``.
    """
    data_dir = root / "adca"
    data_dir.mkdir(parents=True, exist_ok=True)

    t = np.arange(TOTAL_TIMESTEPS, dtype=np.float64)
    # Multi-frequency smooth wave (unique peak over [-45, +45] lags).
    wave = (
        60.0
        + 25.0 * np.sin(2.0 * np.pi * t / 180.0)
        + 15.0 * np.cos(2.0 * np.pi * t / 113.0)
        + 8.0 * np.sin(2.0 * np.pi * t / 71.0)
    )
    gt_total = np.maximum(5, np.rint(wave)).astype(np.int64)
    # Split total into 5 non-negative zones summing strictly to column 5.
    s1 = gt_total // 5
    s2 = gt_total // 5
    s3 = gt_total // 5
    s4 = gt_total // 5
    s5 = gt_total - (s1 + s2 + s3 + s4)
    gt_counts = np.stack([s1, s2, s3, s4, s5, gt_total], axis=1).astype(np.float64)
    assert np.all(gt_counts[:, :5].sum(axis=1) == gt_counts[:, 5])
    scio.savemat(str(data_dir / "gt_counts.mat"), {"gt_counts": gt_counts})

    # Legacy swap split: trainidx/testidx stored as transposed (1, 1140) HDF5 datasets.
    rng = np.random.default_rng(7)
    perm = rng.permutation(TOTAL_TIMESTEPS).astype(np.float64)
    raw_train = np.sort(perm[:1140]).reshape(1, 1140)
    raw_test = np.sort(perm[1140:]).reshape(1, 1140)
    with h5py.File(data_dir / "trainidx15rand.mat", "w") as f:
        f.create_dataset("trainidx", data=raw_train)
        f.create_dataset("testidx", data=raw_test)
    # After legacy swap in load_split_indices: trainidx = raw_test, testidx = raw_train.
    eff_trainidx = raw_test.astype(np.int64).squeeze()
    eff_testidx = raw_train.astype(np.int64).squeeze()

    # Construct WiFi maps in canonical (2280, 140, 80), then transpose to HDF5 (80, 140, 2280).
    # Signal at time t tracks gt_total at (t - lag_s) -> negative lag == -lag_s.
    shifted_idx = np.maximum(0, np.arange(TOTAL_TIMESTEPS) - int(lag_s))
    sig = gt_counts[shifted_idx, 5].astype(np.float64)
    # Asymmetric spatial template to verify orientation is preserved without flipping.
    yy = np.linspace(0.5, 1.5, 140, dtype=np.float64)[:, None]
    xx = np.linspace(0.2, 1.8, 80, dtype=np.float64)[None, :]
    spatial_tmpl = yy * xx
    spatial_tmpl = spatial_tmpl / spatial_tmpl.sum()
    wifi_canonical = (sig[:, None, None] * spatial_tmpl[None, :, :]).astype(np.float64)
    wifi_hdf5 = np.transpose(wifi_canonical, (2, 1, 0))  # (80, 140, 2280) float64
    assert wifi_hdf5.shape == (80, 140, TOTAL_TIMESTEPS)
    with h5py.File(data_dir / BS1_NAME, "w") as f:
        f.create_dataset("des_maps", data=wifi_hdf5)

    if write_videos:
        img_dir = data_dir / "imgdata"
        img_dir.mkdir(parents=True, exist_ok=True)
        for cam_id in cameras:
            v_tr = torch.full((len(eff_trainidx), 3, 80, 160), float(cam_id) * 0.1, dtype=torch.float16)
            v_te = torch.full((len(eff_testidx), 3, 80, 160), float(cam_id) * 0.1, dtype=torch.float16)
            torch.save(v_tr, img_dir / f"crop_video{cam_id}_80x160_train.pt")
            torch.save(v_te, img_dir / f"crop_video{cam_id}_80x160_test.pt")

    return data_dir, wifi_canonical.astype(np.float32), gt_counts[:, 5]


def _write_fake_video_proto_b_ckpts(out_dir: Path, cameras=(1, 2, 3, 4, 5)) -> List[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    resnet_sd = DetectionResNet34(output_size=1, use_attention=True).state_dict()
    paths: List[str] = []
    for cam_id in cameras:
        p = out_dir / f"video_resnet_v{cam_id}_proto_b.pth"
        torch.save(
            {
                "model": resnet_sd,
                "split_protocol": "contiguous_guard",
                "modality": "video",
                "camera_id": cam_id,
            },
            p,
        )
        paths.append(str(p))
    return paths


# ---------------------------------------------------------------------------
# 1. Strict causal zero-future-leakage assertion
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("k", ALL_K_VALUES)
def test_strict_causal_zero_future_leakage(k: int) -> None:
    rng = np.random.default_rng(2026 + k)
    t_len = 80
    wifi_clean = rng.uniform(0.0, 2.0, size=(t_len, 140, 80)).astype(np.float32)
    t0 = 35
    wifi_corrupted = wifi_clean.copy()
    wifi_corrupted[t0 + 1 :, :, :] = 1e6

    stack_clean = torch.from_numpy(build_causal_wifi_stack_at(wifi_clean, t0, k)).unsqueeze(0)
    stack_corr = torch.from_numpy(build_causal_wifi_stack_at(wifi_corrupted, t0, k)).unsqueeze(0)
    assert stack_clean.shape == (1, k, 140, 80)
    assert torch.equal(stack_clean, stack_corr)

    # Also verify oldest -> newest temporal ordering
    expected_oldest = torch.from_numpy(wifi_clean[max(0, t0 - k + 1)])
    expected_newest = torch.from_numpy(wifi_clean[t0])
    assert torch.equal(stack_clean[0, 0], expected_oldest)
    assert torch.equal(stack_clean[0, -1], expected_newest)

    # Boundary t=0 uses strictly causal first-frame replication (never reads t >= 1)
    wifi_b0_corr = wifi_clean.copy()
    wifi_b0_corr[1:, :, :] = 1e6
    s0_clean = torch.from_numpy(build_causal_wifi_stack_at(wifi_clean, 0, k)).unsqueeze(0)
    s0_corr = torch.from_numpy(build_causal_wifi_stack_at(wifi_b0_corr, 0, k)).unsqueeze(0)
    assert torch.equal(s0_clean, s0_corr)
    for ch in range(k):
        assert torch.equal(s0_clean[0, ch], torch.from_numpy(wifi_clean[0]))

    for kernel_type in VALID_KERNEL_TYPES:
        torch.manual_seed(42)
        kernel = CausalTemporalKernel(causal_k=k, kernel_type=kernel_type, exp_tau=5.0)
        kernel.eval()
        with torch.no_grad():
            out_clean = kernel(stack_clean)
            out_corr = kernel(stack_corr)
        assert out_clean.shape == (1, 1, 140, 80)
        assert torch.equal(out_clean, out_corr), f"Future leakage in {kernel_type} (K={k})"


# ---------------------------------------------------------------------------
# 2. Equal test-second set & zero cross-split overlap assertion
# ---------------------------------------------------------------------------
def test_equal_test_seconds_and_zero_cross_split_overlap(tmp_path: Path) -> None:
    data_dir, _, _ = _create_synthetic_adca_dir(tmp_path, write_videos=False)

    ref_val = None
    ref_test = None
    ref_train_aligned = None

    for k in ALL_K_VALUES:
        dm = CausalWifiDataModule(
            data_dir=str(data_dir),
            wifi_file=BS1_NAME,
            causal_window_k=k,
            drop_incomplete_train_prefix=True,
            max_k_ref=30,
            inherent_wifi_window_s=30,
        )
        dm.setup()
        tr_idx = dm.split_indices["train"]
        va_idx = dm.split_indices["val"]
        te_idx = dm.split_indices["test"]

        assert len(va_idx) == 228
        assert len(te_idx) == 532
        assert len(tr_idx) == 1216 - 29  # drops t < 29 for all K in {1,5,10,20,30}
        assert int(tr_idx.min()) == 29

        if ref_val is None:
            ref_val = va_idx
            ref_test = te_idx
            ref_train_aligned = tr_idx
        else:
            assert np.array_equal(va_idx, ref_val)
            assert np.array_equal(te_idx, ref_test)
            assert np.array_equal(tr_idx, ref_train_aligned)

        assert dm.overlap_report["checked"] is True
        assert dm.overlap_report["pairwise_stack_overlap"] == 0
        assert dm.overlap_report["pairwise_effective_overlap"] == 0
        assert dm.overlap_report["effective_support_len"] == 30 + k - 1

    # Boundary K=46 passes (effective support 75 < 77s); K=47 must fail!
    tr_raw, va_raw, te_raw = get_protocol_b_splits()
    rep46 = assert_causal_splits_disjoint(
        filter_causal_train_indices(tr_raw, 46, True, 30),
        va_raw,
        te_raw,
        causal_window_k=PROTOCOL_B_MAX_CAUSAL_K,
        inherent_wifi_window_s=30,
    )
    assert rep46["effective_support_len"] == 75

    with pytest.raises(ValueError, match="exceeds maximum safe limit 46"):
        dm_bad = CausalWifiDataModule(
            data_dir=str(data_dir),
            wifi_file=BS1_NAME,
            causal_window_k=47,
        )
        dm_bad.setup()

    with pytest.raises(ValueError, match="exceeds maximum safe limit 46"):
        dm_fusion_bad = FusionDataModule(
            data_dir=str(data_dir),
            wifi_file=BS1_NAME,
            split_protocol="contiguous_guard",
            causal_window_k=47,
        )
        dm_fusion_bad.setup()

    # Synthetic overlapping splits must fail even when K <= 46
    with pytest.raises(ValueError, match="overlap"):
        assert_causal_splits_disjoint(
            np.arange(0, 100),
            np.arange(110, 130),
            np.arange(200, 220),
            causal_window_k=15,
            inherent_wifi_window_s=30,
        )

    # Default FusionDataModule backward compatibility (K=1, drop_incomplete_train_prefix=None)
    dm_compat = FusionDataModule(
        data_dir=str(data_dir),
        wifi_file=BS1_NAME,
        fusion_video_scheme=0,
        split_protocol="contiguous_guard",
    )
    dm_compat.setup()
    assert len(dm_compat.split_indices["train"]) == 1216
    assert len(dm_compat.split_indices["val"]) == 228
    assert len(dm_compat.split_indices["test"]) == 532


# ---------------------------------------------------------------------------
# 3. Kernel parameter budget & initialization contract
# ---------------------------------------------------------------------------
def test_kernel_param_budget_init_and_export() -> None:
    for k in (*ALL_K_VALUES, PROTOCOL_B_MAX_CAUSAL_K):
        x = torch.randn(2, k, 140, 80)

        for kt in VALID_KERNEL_TYPES:
            kernel = CausalTemporalKernel(causal_k=k, kernel_type=kt, exp_tau=5.0)
            n_params = kernel.num_trainable_parameters()
            weights = kernel.export_kernel_weights()
            info = kernel.export_kernel_info()

            # Must be pure JSON-serializable list[float] of length K
            assert isinstance(weights, list) and len(weights) == k
            assert all(isinstance(v, float) for v in weights)
            assert json.dumps(weights)
            assert json.dumps(info)

            if kt in ("identity", "fixed_uniform", "fixed_trunc_exp"):
                assert n_params == 0
            else:
                assert n_params < 5000, f"{kt} at K={k} has {n_params} >= 5000 params"

            if kt == "fixed_uniform":
                assert abs(sum(weights) - 1.0) < 1e-6
                assert all(abs(w - 1.0 / k) < 1e-6 for w in weights)
            elif kt == "fixed_trunc_exp":
                assert abs(sum(weights) - 1.0) < 1e-6
                if k > 1:
                    assert all(weights[i] < weights[i + 1] for i in range(k - 1))
            elif kt in ("learned_signed_fir", "learned_signed_dw"):
                with torch.no_grad():
                    out = kernel(x)
                max_diff = float((out - x[:, -1:, :, :]).abs().max().item())
                assert max_diff < 1e-6, f"{kt} (K={k}) step-0 identity violated: max_diff={max_diff}"
                if kt == "learned_signed_fir":
                    assert weights == [0.0] * (k - 1) + [1.0]

    # Invalid tau and shape mismatches must fail loudly
    for bad_tau in (0.0, -3.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="exp_tau"):
            CausalTemporalKernel(causal_k=5, kernel_type="fixed_trunc_exp", exp_tau=bad_tau)

    k5 = CausalTemporalKernel(causal_k=5, kernel_type="learned_signed_fir")
    with pytest.raises(ValueError, match="channel count"):
        k5(torch.randn(2, 4, 140, 80))
    with pytest.raises(ValueError, match="4D input"):
        k5(torch.randn(2, 5, 140))


# ---------------------------------------------------------------------------
# 4. Lead compensation learnability unit test (synthetic 5s lagged signal)
# ---------------------------------------------------------------------------
def test_signed_fir_learns_lead_compensation_over_fixed_nonneg_kernels() -> None:
    torch.manual_seed(123)
    k = 12
    lag_s = 5
    t_total = 400
    t = torch.arange(t_total, dtype=torch.float32)
    # Smooth target wave; observed signal lags target by lag_s=5 seconds.
    y_wave = (
        torch.sin(2.0 * torch.pi * t / 60.0)
        + 0.4 * torch.cos(2.0 * torch.pi * t / 37.0)
    )
    x_obs = torch.zeros(t_total, dtype=torch.float32)
    x_obs[lag_s:] = y_wave[:-lag_s]

    valid_idx = torch.arange(k + lag_s, t_total)
    # Build oldest -> newest causal stacks shaped (N, K, 8, 8)
    lags = torch.arange(k - 1, -1, -1)
    gather = valid_idx[:, None] - lags[None, :]
    x_stacks = x_obs[gather].unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 8, 8).contiguous()
    y_targets = y_wave[valid_idx].view(-1, 1, 1, 1).expand(-1, 1, 8, 8).contiguous()

    # Fixed non-negative baselines
    k_unif = CausalTemporalKernel(causal_k=k, kernel_type="fixed_uniform")
    k_exp = CausalTemporalKernel(causal_k=k, kernel_type="fixed_trunc_exp", exp_tau=4.0)
    with torch.no_grad():
        mse_unif = float(((k_unif(x_stacks) - y_targets) ** 2).mean().item())
        mse_exp = float(((k_exp(x_stacks) - y_targets) ** 2).mean().item())
        mae_unif = float((k_unif(x_stacks) - y_targets).abs().mean().item())
        mae_exp = float((k_exp(x_stacks) - y_targets).abs().mean().item())
    best_fixed_mse = min(mse_unif, mse_exp)
    best_fixed_mae = min(mae_unif, mae_exp)

    # Train learned_signed_fir via gradient descent
    k_fir = CausalTemporalKernel(causal_k=k, kernel_type="learned_signed_fir")
    opt = torch.optim.Adam(k_fir.parameters(), lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        pred = k_fir(x_stacks)
        loss = torch.mean((pred - y_targets) ** 2)
        loss.backward()
        opt.step()

    with torch.no_grad():
        pred_fir = k_fir(x_stacks)
        mse_fir = float(((pred_fir - y_targets) ** 2).mean().item())
        mae_fir = float((pred_fir - y_targets).abs().mean().item())
    w_fir = k_fir.export_kernel_weights()

    assert any(w > 0.0 for w in w_fir), f"Expected positive FIR weights, got {w_fir}"
    assert any(w < 0.0 for w in w_fir), f"Expected negative FIR weights, got {w_fir}"
    assert mse_fir < 0.25 * best_fixed_mse, (
        f"FIR MSE {mse_fir:.6f} not < 0.25x best fixed MSE {best_fixed_mse:.6f}"
    )
    assert mae_fir < 0.25 * best_fixed_mae, (
        f"FIR MAE {mae_fir:.6f} not < 0.25x best fixed MAE {best_fixed_mae:.6f}"
    )

    # Also verify learned_signed_dw backpropagates cleanly and reduces error
    k_dw = CausalTemporalKernel(causal_k=k, kernel_type="learned_signed_dw", dw_hidden_channels=16)
    opt_dw = torch.optim.Adam(k_dw.parameters(), lr=1e-2)
    with torch.no_grad():
        mse_dw_init = float(((k_dw(x_stacks) - y_targets) ** 2).mean().item())
    for _ in range(25):
        opt_dw.zero_grad()
        loss_dw = torch.mean((k_dw(x_stacks) - y_targets) ** 2)
        loss_dw.backward()
        opt_dw.step()
    with torch.no_grad():
        mse_dw_after = float(((k_dw(x_stacks) - y_targets) ** 2).mean().item())
    assert mse_dw_after < mse_dw_init


# ---------------------------------------------------------------------------
# 5. End-to-end smoke, freeze .eval() lock, lag recovery & paired eval CLI
# ---------------------------------------------------------------------------
def test_end_to_end_pretrain_fusion_freeze_lock_and_lag_eval(tmp_path: Path) -> None:
    lag_s = 5
    data_dir, wifi_expected, gt_total = _create_synthetic_adca_dir(
        tmp_path, lag_s=lag_s, write_videos=True, cameras=(3, 5, 4)
    )

    # Verify HDF5 (80, 140, 2280) float64 transposes to (2280, 1, 140, 80) float32 without flip
    wifi_loaded = load_wifi_array(str(data_dir / BS1_NAME))
    assert wifi_loaded.shape == (TOTAL_TIMESTEPS, 1, 140, 80)
    assert wifi_loaded.dtype == np.float32
    assert np.allclose(wifi_loaded[:, 0], wifi_expected, rtol=1e-5, atol=1e-6)

    # Direct timestamp-aware lag sanity check across disjoint Protocol B test segments
    _, _, te_idx = get_protocol_b_splits()
    sig_sum_te = wifi_loaded[te_idx, 0].sum(axis=(1, 2))
    lag_res = compute_timestamp_aware_lag(sig_sum_te, gt_total[te_idx], te_idx, max_lag=45)
    assert lag_res["peak_lag"] == -lag_s
    assert lag_res["peak_corr"] > 0.99

    # Constant signal must return 0.0 safely (no NaN)
    const_lag = compute_timestamp_aware_lag(np.ones_like(sig_sum_te), gt_total[te_idx], te_idx, max_lag=10)
    assert const_lag["peak_corr"] == 0.0

    # End-to-end unimodal pretraining across 4 kernels at K=5
    kernel_specs = [
        ("identity", None),
        ("fixed_uniform", None),
        ("fixed_trunc_exp", 3.0),
        ("learned_signed_fir", None),
    ]
    ckpt_by_kernel: Dict[str, Path] = {}
    train_shas: List[str] = []

    for kt, tau in kernel_specs:
        out_dir = tmp_path / f"pretrain_{kt}"
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "pretrain_unimodal.py"),
            "--modality",
            "wifi",
            "--data-dir",
            str(data_dir),
            "--wifi-file",
            BS1_NAME,
            "--causal-k",
            "5",
            "--kernel-type",
            kt,
            "--max-k-ref",
            "30",
            "--drop-incomplete-train-prefix",
            "--inherent-wifi-window-s",
            "30",
            "--epochs",
            "2",
            "--min-select-epoch",
            "1",
            "--batch-size",
            "128",
            "--device",
            "cpu",
            "--seed",
            "11",
            "--output-dir",
            str(out_dir),
        ]
        if tau is not None:
            cmd.extend(["--exp-tau", str(tau)])
        subprocess.run(cmd, cwd=str(ROOT), check=True)

        summary = json.loads((out_dir / "pretrain_summary.json").read_text(encoding="utf-8"))
        wifi_art = summary["artifacts"]["wifi"]
        assert wifi_art["kernel_type"] == kt
        assert wifi_art["causal_k"] == 5
        assert wifi_art["wifi_file"] == BS1_NAME
        assert isinstance(wifi_art["learned_weights"], list) and len(wifi_art["learned_weights"]) == 5
        if tau is not None:
            assert wifi_art["exp_tau"] == pytest.approx(tau)
        train_shas.append(wifi_art["train_indices_sha256"])

        ckpt_path = Path(wifi_art["ckpt_path"])
        assert ckpt_path.exists()
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert raw_ckpt["split_protocol"] == "contiguous_guard"
        assert raw_ckpt["kernel_type"] == kt
        assert raw_ckpt["causal_k"] == 5
        assert "kernel_state_dict" in raw_ckpt
        assert "wifi_backbone_state_dict" in raw_ckpt
        ckpt_by_kernel[kt] = ckpt_path

    # All K=5 runs share exact identical aligned train indices
    assert len(set(train_shas)) == 1

    # Instantiate 3V CausalFusionNet via Hydra proto_b_m02_causal.yaml
    video_ckpts = _write_fake_video_proto_b_ckpts(tmp_path / "video_proto_b", cameras=(3, 5, 4))
    fir_ckpt = ckpt_by_kernel["learned_signed_fir"]

    config_dir = str(ROOT / "configs")
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=proto_b_m02_causal"],
        )
    with open_dict(cfg):
        cfg.paths.root_dir = str(ROOT)
        cfg.data.data_dir = str(data_dir)
        cfg.data.batch_size = 4
        cfg.data.num_workers = 0
        cfg.data.causal_window_k = 5
        cfg.model.net.kernel_type = "learned_signed_fir"
        cfg.model.net.wifi_pretrain_path = str(fir_ckpt)
        cfg.model.net.video_config.pretrained_list = video_ckpts

    dm = hydra.utils.instantiate(cfg.data)
    lit_frozen = hydra.utils.instantiate(cfg.model)
    validate_datamodule_model_contract(dm, lit_frozen)
    assert isinstance(lit_frozen.net, CausalFusionNet)

    # Mismatched kernel_type checkpoint must be rejected loudly (both direct and via Hydra)
    with pytest.raises(ValueError, match="kernel_type mismatch"):
        CausalFusionNet(
            wifi_config={"pretrained_path": str(ckpt_by_kernel["fixed_uniform"]), "expected_split_protocol": "contiguous_guard", "freeze": True, "use_attention": True},
            video_config={"pretrained_list": video_ckpts, "expected_split_protocol": "contiguous_guard", "freeze": True, "use_attention": True},
            fusion_config={"fusion_video_scheme": 3, "video_indices": [3, 5, 4, 2, 1], "output_size": 5},
            causal_k=5,
            kernel_type="learned_signed_fir",
        )
    with pytest.raises(hydra.errors.InstantiationException) as exc_info:
        with open_dict(cfg):
            cfg_bad = cfg.copy()
            cfg_bad.model.net.wifi_pretrain_path = str(ckpt_by_kernel["fixed_uniform"])
        hydra.utils.instantiate(cfg_bad.model)
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert "kernel_type mismatch" in str(exc_info.value.__cause__)

    dm.setup()
    (wifi_b, vid_b), target_b = next(iter(dm.train_dataloader()))
    assert wifi_b.shape == (4, 5, 140, 80)
    assert vid_b.shape == (4, 9, 80, 160)

    # Verify strict .eval() freeze lock for freeze_kernel=True
    bn_before = {
        f"{n}.running_mean": m.running_mean.detach().clone()
        for n, m in lit_frozen.net.named_modules()
        if isinstance(m, nn.BatchNorm2d)
    }
    kernel_w_before = lit_frozen.net.causal_kernel.weights.detach().clone()
    lenet_w_before = lit_frozen.net.lenet.conv1.weight.detach().clone()

    lit_frozen.train()
    assert lit_frozen.net.lenet.training is False
    assert all(r.training is False for r in lit_frozen.net.resnet_models)
    assert lit_frozen.net.causal_kernel.training is False

    opt_f = torch.optim.Adam([p for p in lit_frozen.parameters() if p.requires_grad], lr=1e-3)
    opt_f.zero_grad()
    loss_f, preds_f, _ = lit_frozen.model_step(((wifi_b, vid_b), target_b))
    assert preds_f.shape == (4, 5)
    loss_f.backward()
    opt_f.step()

    assert torch.equal(lit_frozen.net.causal_kernel.weights, kernel_w_before)
    assert torch.equal(lit_frozen.net.lenet.conv1.weight, lenet_w_before)
    for n, m in lit_frozen.net.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            assert torch.equal(bn_before[f"{n}.running_mean"], m.running_mean)

    # Save a Lightning checkpoint for fusion lag eval
    fusion_ckpt = tmp_path / "fusion_fir_k5.ckpt"
    torch.save({"state_dict": lit_frozen.state_dict()}, fusion_ckpt)

    # Verify freeze_kernel=False updates kernel while keeping DetectionLeNet & ResNets locked in eval
    with open_dict(cfg):
        cfg.model.net.freeze_kernel = False
        cfg.model.net.wifi_pretrain_path = str(fir_ckpt)
    lit_unfrozen = hydra.utils.instantiate(cfg.model)
    k_before = lit_unfrozen.net.causal_kernel.weights.detach().clone()
    lenet_before = lit_unfrozen.net.lenet.conv1.weight.detach().clone()

    lit_unfrozen.train()
    assert lit_unfrozen.net.causal_kernel.training is True
    assert lit_unfrozen.net.lenet.training is False
    assert all(r.training is False for r in lit_unfrozen.net.resnet_models)

    opt_u = torch.optim.Adam([p for p in lit_unfrozen.parameters() if p.requires_grad], lr=1e-2)
    opt_u.zero_grad()
    loss_u, _, _ = lit_unfrozen.model_step(((wifi_b, vid_b), target_b))
    loss_u.backward()
    assert lit_unfrozen.net.causal_kernel.weights.grad is not None
    opt_u.step()

    assert not torch.equal(lit_unfrozen.net.causal_kernel.weights, k_before)
    assert torch.equal(lit_unfrozen.net.lenet.conv1.weight, lenet_before)

    # Run eval_m02_lag_and_metrics.py in paired WiFi-only mode via manifest
    manifest_path = tmp_path / "wifi_manifest.json"
    manifest_entries = [
        {"label": f"wifi_{kt}_k5", "mode": "wifi_only", "ckpt_path": str(p), "data_dir": str(data_dir)}
        for kt, p in ckpt_by_kernel.items()
    ]
    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")

    paired_json = tmp_path / "paired_wifi_eval.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval_m02_lag_and_metrics.py"),
            "--manifest",
            str(manifest_path),
            "--device",
            "cpu",
            "--output-json",
            str(paired_json),
        ],
        cwd=str(ROOT),
        check=True,
    )
    paired_rep = json.loads(paired_json.read_text(encoding="utf-8"))
    expected_te_sha = compute_indices_sha256(te_idx)
    assert paired_rep["eval_indices_count"] == 532
    assert paired_rep["eval_indices_sha256"] == expected_te_sha
    assert "5" in paired_rep["paired_by_k"]
    assert len(paired_rep["paired_by_k"]["5"]["runs"]) == 4

    # Check identity signal peak lag recovers exact -5s across disjoint test segments
    id_run = [r for r in paired_rep["runs"] if r["kernel_type"] == "identity"][0]
    assert id_run["peak_lag_signal"] == -lag_s
    for field in ("TotalMAE", "SumMAE", "S1+S2 (U)", "S3", "Cancel%", "peak_lag_pred", "peak_lag_signal"):
        assert field in id_run

    # Check paired deltas exist for learned_signed_fir vs fixed_uniform, fixed_trunc_exp, identity
    fir_cmp = paired_rep["paired_by_k"]["5"]["comparisons"][0]
    assert "vs_fixed_uniform" in fir_cmp["deltas"]
    assert "vs_fixed_trunc_exp" in fir_cmp["deltas"]
    assert "vs_identity" in fir_cmp["deltas"]

    # Run eval_m02_lag_and_metrics.py in 3V fusion mode
    fusion_json = tmp_path / "fusion_eval.json"
    vid_list_override = "model.net.video_config.pretrained_list=[" + ",".join(
        f'"{Path(p).as_posix()}"' for p in video_ckpts
    ) + "]"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval_m02_lag_and_metrics.py"),
            "--fusion-ckpt",
            str(fusion_ckpt),
            "--experiment",
            "proto_b_m02_causal",
            "-o",
            f"data.data_dir={data_dir.as_posix()}",
            "-o",
            "data.causal_window_k=5",
            "-o",
            "data.batch_size=128",
            "-o",
            "model.net.kernel_type=learned_signed_fir",
            "-o",
            f"model.net.wifi_pretrain_path={fir_ckpt.as_posix()}",
            "-o",
            vid_list_override,
            "--device",
            "cpu",
            "--output-json",
            str(fusion_json),
        ],
        cwd=str(ROOT),
        check=True,
    )
    fusion_rep = json.loads(fusion_json.read_text(encoding="utf-8"))
    assert fusion_rep["eval_indices_count"] == 532
    assert fusion_rep["eval_indices_sha256"] == expected_te_sha
    assert fusion_rep["kernel_type"] == "learned_signed_fir"
    assert fusion_rep["causal_k"] == 5
    for field in ("TotalMAE", "SumMAE", "S1+S2 (U)", "S3", "Cancel%", "peak_lag_pred", "peak_lag_signal", "paired_by_k"):
        assert field in fusion_rep

    # Paired summary must reject mismatched eval_indices_sha256
    bad_run = dict(id_run)
    bad_run["eval_indices_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="mismatch"):
        build_paired_summary([id_run, bad_run])
