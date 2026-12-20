"""Self-contained CPU contract tests for HDANet M02 (causal bs1 temporal kernels).

Uses only synthetic data inside ``tmp_path`` (no mounted real .mat/video files,
zero ``sklearn`` / ``cv2`` dependencies).
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import hydra
import numpy as np
import pytest
import rootutils
import scipy.io as scio
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import open_dict
from torch import nn

from scripts.eval_m02_lag_and_metrics import (
    build_paired_summary,
    compute_timestamp_aware_lag,
    evaluate_fusion_ckpt_m02,
)
from scripts.eval_offline import evaluate_fusion_ckpt
from src.data.causal_wifi_datamodule import (
    CausalWifiDataModule,
    PROTOCOL_B_MAX_CAUSAL_K,
    assert_causal_splits_disjoint,
    build_causal_wifi_stack_at,
    compute_indices_sha256,
    filter_causal_train_indices,
    resolve_inherent_wifi_window_s,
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


# ---------------------------------------------------------------------------
# 6. Codex R1 regression tests (P1-1, P1-2, P1-3, P2-1)
# ---------------------------------------------------------------------------
def test_r1_p1_1_sw60_inherent_window_resolution_and_overlap(tmp_path: Path) -> None:
    sw60_name = "des_maps_wifi_fz15_sigma2_bs1_sw60.mat"
    assert resolve_inherent_wifi_window_s(sw60_name, None) == 60
    assert resolve_inherent_wifi_window_s(BS1_NAME, None) == 30
    assert resolve_inherent_wifi_window_s("synthetic_custom.mat", None) == 30
    assert resolve_inherent_wifi_window_s("synthetic_custom.mat", 45) == 45

    with pytest.raises(ValueError, match="Conflicting inherent_wifi_window_s=30"):
        resolve_inherent_wifi_window_s(sw60_name, 30)
    with pytest.raises(ValueError, match="Conflicting inherent_wifi_window_s=60"):
        resolve_inherent_wifi_window_s(BS1_NAME, 60)

    data_dir, _, _ = _create_synthetic_adca_dir(tmp_path, write_videos=False)
    # Copy synthetic bs1 .mat as sw60 filename to exercise real filename resolution.
    import shutil

    shutil.copy2(data_dir / BS1_NAME, data_dir / sw60_name)

    # sw60 + K=1 (effective_len=60 < 77) stays backward-compatible and passes.
    dm_sw60_k1 = CausalWifiDataModule(
        data_dir=str(data_dir),
        wifi_file=sw60_name,
        causal_window_k=1,
        inherent_wifi_window_s=None,
    )
    dm_sw60_k1.setup()
    assert dm_sw60_k1.resolved_inherent_wifi_window_s == 60
    assert dm_sw60_k1.overlap_report["effective_support_len"] == 60
    assert dm_sw60_k1.overlap_report["pairwise_effective_overlap"] == 0

    # sw60 + K=20 (effective_len=79 >= 77) must fail with overlap [1442, 1443]!
    with pytest.raises(ValueError, match="1442"):
        dm_sw60_k20 = CausalWifiDataModule(
            data_dir=str(data_dir),
            wifi_file=sw60_name,
            causal_window_k=20,
            inherent_wifi_window_s=None,
        )
        dm_sw60_k20.setup()

    with pytest.raises(ValueError, match="1443"):
        dm_f_sw60 = FusionDataModule(
            data_dir=str(data_dir),
            wifi_file=sw60_name,
            split_protocol="contiguous_guard",
            fusion_video_scheme=0,
            causal_window_k=20,
            inherent_wifi_window_s=None,
        )
        dm_f_sw60.setup()

    # Forcing inherent_wifi_window_s=30 on sw60.mat must raise ValueError immediately.
    with pytest.raises(ValueError, match="Conflicting inherent_wifi_window_s=30"):
        CausalWifiDataModule(
            data_dir=str(data_dir),
            wifi_file=sw60_name,
            causal_window_k=20,
            inherent_wifi_window_s=30,
        )

    # pretrain_unimodal.py CLI must also reject sw60 + K=20 overlap.
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "pretrain_unimodal.py"),
            "--modality",
            "wifi",
            "--data-dir",
            str(data_dir),
            "--wifi-file",
            sw60_name,
            "--causal-k",
            "20",
            "--kernel-type",
            "fixed_uniform",
            "--epochs",
            "1",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path / "sw60_fail"),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert res.returncode != 0
    assert "1442" in (res.stderr + res.stdout)


def test_r1_p1_2_kernel_signature_and_ckpt_contract_guards(tmp_path: Path) -> None:
    # 1) Direct CausalTemporalKernel state_dict signature guards (0 trainable params added)
    k_exp2 = CausalTemporalKernel(causal_k=5, kernel_type="fixed_trunc_exp", exp_tau=2.0)
    k_exp5 = CausalTemporalKernel(causal_k=5, kernel_type="fixed_trunc_exp", exp_tau=5.0)
    k_unif = CausalTemporalKernel(causal_k=5, kernel_type="fixed_uniform")
    assert k_exp2.num_trainable_parameters() == 0
    assert k_unif.num_trainable_parameters() == 0

    with pytest.raises(ValueError, match="signature mismatch"):
        k_unif.load_state_dict(k_exp2.state_dict(), strict=True)
    with pytest.raises(ValueError, match="exp_tau mismatch"):
        k_exp5.load_state_dict(k_exp2.state_dict(), strict=True)

    k_fir_raw = CausalTemporalKernel(causal_k=5, kernel_type="learned_signed_fir", nonneg_output=False)
    k_fir_nn = CausalTemporalKernel(causal_k=5, kernel_type="learned_signed_fir", nonneg_output=True)
    with pytest.raises(ValueError, match="signature mismatch"):
        k_fir_nn.load_state_dict(k_fir_raw.state_dict(), strict=True)

    # Stripping signature buffers must also be rejected.
    stripped = {k: v for k, v in k_fir_raw.state_dict().items() if not k.startswith("_kernel_")}
    with pytest.raises(ValueError, match="missing contract signature"):
        k_fir_raw.load_state_dict(stripped, strict=False)

    # 2) Detached Lightning .ckpt m02_contract persistence, weights_only=True safety,
    #    conflict rejection, explicit None seed preservation, legacy seed=None, and resume seed guard.
    data_dir, _, _ = _create_synthetic_adca_dir(
        tmp_path, lag_s=5, write_videos=True, cameras=(3, 5, 4)
    )
    video_ckpts = _write_fake_video_proto_b_ckpts(tmp_path / "vid_proto_b", cameras=(3, 5, 4))
    wifi_exp_ckpt = tmp_path / "wifi_exp2_k5.pth"
    torch.save(
        {
            "split_protocol": "contiguous_guard",
            "kernel_type": "fixed_trunc_exp",
            "causal_k": 5,
            "exp_tau": 2.0,
            "kernel_nonneg_output": False,
            "kernel_state_dict": k_exp2.state_dict(),
            "wifi_backbone_state_dict": DetectionLeNet(output_size=5, use_attention=True).state_dict(),
        },
        wifi_exp_ckpt,
    )

    net_exp = CausalFusionNet(
        wifi_config={"pretrained_path": None, "expected_split_protocol": "contiguous_guard", "freeze": True, "use_attention": True},
        video_config={"pretrained_list": video_ckpts, "expected_split_protocol": "contiguous_guard", "freeze": True, "use_attention": True},
        fusion_config={"fusion_video_scheme": 3, "video_indices": [3, 5, 4, 2, 1], "output_size": 5},
        causal_k=5,
        kernel_type="fixed_trunc_exp",
        exp_tau=2.0,
        kernel_nonneg_output=False,
        wifi_pretrain_path=str(wifi_exp_ckpt),
    )
    lit_exp = FusionLitModule(net=net_exp, optimizer=None, scheduler=None, compile=False)
    lit_exp.set_train_seed(77, explicit=True)
    lit_exp.set_data_contract(
        {
            "wifi_file": BS1_NAME,
            "causal_window_k": 5,
            "drop_incomplete_train_prefix": True,
            "max_k_ref": 30,
            "inherent_wifi_window_s": 30,
            "split_protocol": "contiguous_guard",
            "fusion_video_scheme": 3,
            "video_list": [3, 5, 4, 2, 1],
        }
    )

    ckpt_dir = tmp_path / "detached_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_seed77 = ckpt_dir / "exp2_seed77.ckpt"
    payload77: Dict[str, Any] = {"state_dict": lit_exp.state_dict()}
    lit_exp.on_save_checkpoint(payload77)
    torch.save(payload77, ckpt_seed77)

    # Pure-tensor / pure-primitive contract must survive weights_only=True!
    reloaded_wo = torch.load(ckpt_seed77, map_location="cpu", weights_only=True)
    assert reloaded_wo["m02_contract"]["train_seed"] == 77
    assert reloaded_wo["m02_contract"]["kernel"]["kernel_type"] == "fixed_trunc_exp"
    assert reloaded_wo["m02_contract"]["kernel"]["exp_tau"] == pytest.approx(2.0)

    # Resume seed guard: explicit new seed is NOT overwritten by on_load_checkpoint
    lit_resume_explicit = FusionLitModule(net=net_exp, optimizer=None, scheduler=None, compile=False)
    lit_resume_explicit.set_train_seed(99, explicit=True)
    lit_resume_explicit.on_load_checkpoint(reloaded_wo)
    assert lit_resume_explicit._train_seed == 99

    # Non-explicit resume restores checkpoint seed
    lit_resume_auto = FusionLitModule(net=net_exp, optimizer=None, scheduler=None, compile=False)
    lit_resume_auto.set_train_seed(42, explicit=False)
    lit_resume_auto.on_load_checkpoint(reloaded_wo)
    assert lit_resume_auto._train_seed == 77

    # on_load_checkpoint must reject mismatched kernel config
    net_unif = CausalFusionNet(
        wifi_config={"pretrained_path": None, "expected_split_protocol": "contiguous_guard", "freeze": True, "use_attention": True},
        video_config={"pretrained_list": video_ckpts, "expected_split_protocol": "contiguous_guard", "freeze": True, "use_attention": True},
        fusion_config={"fusion_video_scheme": 3, "video_indices": [3, 5, 4, 2, 1], "output_size": 5},
        causal_k=5,
        kernel_type="fixed_uniform",
        wifi_pretrain_path=None,
    )
    lit_unif = FusionLitModule(net=net_unif, optimizer=None, scheduler=None, compile=False)
    with pytest.raises(ValueError, match="contract mismatch"):
        lit_unif.on_load_checkpoint(reloaded_wo)

    # Offline eval auto-aligns detached ckpt without kernel overrides & preserves seed=77
    vid_list_ov = "model.net.video_config.pretrained_list=[" + ",".join(
        f'"{Path(p).as_posix()}"' for p in video_ckpts
    ) + "]"
    base_ovs = [
        f"data.data_dir={data_dir.as_posix()}",
        "data.batch_size=128",
        f"model.net.wifi_pretrain_path={wifi_exp_ckpt.as_posix()}",
        vid_list_ov,
    ]
    rep_m02 = evaluate_fusion_ckpt_m02(
        ckpt_path=str(ckpt_seed77),
        experiment="proto_b_m02_causal",
        overrides=base_ovs,
        split="test",
        device_arg="cpu",
    )
    assert rep_m02["seed"] == 77
    assert rep_m02["kernel_type"] == "fixed_trunc_exp"
    assert rep_m02["exp_tau"] == pytest.approx(2.0)
    assert rep_m02["causal_k"] == 5

    # eval_offline.py must also preserve seed=77 and reject conflicting overrides
    import argparse

    ns_ok = argparse.Namespace(
        ckpt=str(ckpt_seed77),
        config_name="train.yaml",
        experiment="proto_b_m02_causal",
        override=base_ovs,
        split="test",
        device="cpu",
        save_preds_npz=None,
    )
    rep_off = evaluate_fusion_ckpt(ns_ok)
    assert rep_off["seed"] == 77
    assert rep_off["kernel_type"] == "fixed_trunc_exp"
    assert rep_off["exp_tau"] == pytest.approx(2.0)

    # Conflicting explicit overrides must be rejected loudly in both evaluators
    for bad_ov in (
        "model.net.kernel_type=fixed_uniform",
        "model.net.exp_tau=5.0",
        "model.net.kernel_nonneg_output=true",
        "data.causal_window_k=10",
    ):
        with pytest.raises(ValueError, match="m02_contract"):
            evaluate_fusion_ckpt_m02(
                ckpt_path=str(ckpt_seed77),
                experiment="proto_b_m02_causal",
                overrides=base_ovs + [bad_ov],
                split="test",
                device_arg="cpu",
            )
        ns_bad = argparse.Namespace(**{**vars(ns_ok), "override": base_ovs + [bad_ov]})
        with pytest.raises(ValueError, match="m02_contract"):
            evaluate_fusion_ckpt(ns_bad)

    # Explicit train_seed=None must stay None (never replaced with default 42)
    ckpt_none_seed = ckpt_dir / "exp2_seed_none.ckpt"
    lit_exp.set_train_seed(None, explicit=True)
    payload_none: Dict[str, Any] = {"state_dict": lit_exp.state_dict()}
    lit_exp.on_save_checkpoint(payload_none)
    torch.save(payload_none, ckpt_none_seed)
    rep_none = evaluate_fusion_ckpt_m02(
        ckpt_path=str(ckpt_none_seed),
        experiment="proto_b_m02_causal",
        overrides=base_ovs,
        split="test",
        device_arg="cpu",
    )
    assert rep_none["seed"] is None

    # Legacy ckpt without m02_contract or sibling .hydra/ must report seed=None (NOT 42!)
    ckpt_legacy = ckpt_dir / "legacy_no_contract.ckpt"
    torch.save({"state_dict": lit_exp.state_dict()}, ckpt_legacy)
    rep_legacy = evaluate_fusion_ckpt_m02(
        ckpt_path=str(ckpt_legacy),
        experiment="proto_b_m02_causal",
        overrides=base_ovs + [
            "data.causal_window_k=5",
            "model.net.kernel_type=fixed_trunc_exp",
            "model.net.exp_tau=2.0",
        ],
        split="test",
        device_arg="cpu",
    )
    assert rep_legacy["seed"] is None


def test_r1_p1_3_paired_summary_order_independent_and_seed_matched() -> None:
    sha = "a" * 64

    def _run(label: str, kt: str, seed, total_mae: float, tau=None, k: int = 5):
        return {
            "label": label,
            "mode": "wifi_only",
            "causal_k": k,
            "kernel_type": kt,
            "exp_tau": tau,
            "seed": seed,
            "TotalMAE": total_mae,
            "SumMAE": total_mae + 1.0,
            "S1+S2 (U)": total_mae * 0.4,
            "S3": total_mae * 0.2,
            "Cancel%": 20.0,
            "peak_lag_pred": -5,
            "peak_corr_pred": 0.9,
            "peak_lag_signal": -5,
            "peak_corr_signal": 0.9,
            "num_trainable_kernel_params": 6 if kt.startswith("learned") else 0,
            "learned_weights": [0.0] * (k - 1) + [1.0],
            "eval_indices_count": 532,
            "eval_indices_sha256": sha,
        }

    runs_a = [
        _run("unif_s10", "fixed_uniform", 10, 10.0),
        _run("unif_s20", "fixed_uniform", 20, 14.0),
        _run("exp2_s10", "fixed_trunc_exp", 10, 11.0, tau=2.0),
        _run("exp5_s10", "fixed_trunc_exp", 10, 13.0, tau=5.0),
        _run("exp2_s20", "fixed_trunc_exp", 20, 15.0, tau=2.0),
        _run("exp5_s20", "fixed_trunc_exp", 20, 17.0, tau=5.0),
        _run("fir_s10", "learned_signed_fir", 10, 9.0),
        _run("fir_s20", "learned_signed_fir", 20, 12.0),
    ]
    runs_b = list(reversed(runs_a))
    sum_a = build_paired_summary(runs_a)
    sum_b = build_paired_summary(runs_b)

    # Arbitrary permutation yields identical JSON output
    assert json.dumps(sum_a, sort_keys=True) == json.dumps(sum_b, sort_keys=True)

    cmps = {c["seed"]: c for c in sum_a["paired_by_k"]["5"]["comparisons"]}
    # Seed 10 matches seed 10 uniform (10.0) -> 9.0 - 10.0 = -1.0 (exact_seed)
    assert cmps[10]["deltas"]["vs_fixed_uniform"]["TotalMAE"] == pytest.approx(-1.0)
    assert cmps[10]["pairing_modes"]["vs_fixed_uniform"] == "exact_seed"
    # Seed 20 matches seed 20 uniform (14.0) -> 12.0 - 14.0 = -2.0 (exact_seed)
    assert cmps[20]["deltas"]["vs_fixed_uniform"]["TotalMAE"] == pytest.approx(-2.0)
    assert cmps[20]["pairing_modes"]["vs_fixed_uniform"] == "exact_seed"
    # Multiple taus do NOT overwrite each other
    assert cmps[10]["deltas"]["vs_fixed_trunc_exp_tau2.0"]["TotalMAE"] == pytest.approx(-2.0)
    assert cmps[10]["deltas"]["vs_fixed_trunc_exp_tau5.0"]["TotalMAE"] == pytest.approx(-4.0)
    assert cmps[20]["deltas"]["vs_fixed_trunc_exp_tau2.0"]["TotalMAE"] == pytest.approx(-3.0)
    assert cmps[20]["deltas"]["vs_fixed_trunc_exp_tau5.0"]["TotalMAE"] == pytest.approx(-5.0)

    # Duplicate key must raise ValueError
    with pytest.raises(ValueError, match="Duplicate run key"):
        build_paired_summary(runs_a + [_run("unif_s10_dup", "fixed_uniform", 10, 99.0)])

    # Ambiguous multi-seed baseline with unmatched target seed must raise ValueError
    with pytest.raises(ValueError, match="Ambiguous multi-seed baseline"):
        build_paired_summary(
            [
                _run("unif_s10", "fixed_uniform", 10, 10.0),
                _run("unif_s20", "fixed_uniform", 20, 14.0),
                _run("fir_s30", "learned_signed_fir", 30, 11.0),
            ]
        )


def test_r1_p2_1_eval_train_split_ignores_shuffle_train(tmp_path: Path) -> None:
    lag_s = 5
    data_dir, _, _ = _create_synthetic_adca_dir(
        tmp_path, lag_s=lag_s, write_videos=True, cameras=(3, 5, 4)
    )
    video_ckpts = _write_fake_video_proto_b_ckpts(tmp_path / "vid_p2", cameras=(3, 5, 4))
    k_id = CausalTemporalKernel(causal_k=5, kernel_type="identity")
    wifi_ckpt = tmp_path / "wifi_id_k5.pth"
    torch.save(
        {
            "split_protocol": "contiguous_guard",
            "kernel_type": "identity",
            "causal_k": 5,
            "kernel_nonneg_output": False,
            "kernel_state_dict": k_id.state_dict(),
            "wifi_backbone_state_dict": DetectionLeNet(output_size=5, use_attention=True).state_dict(),
        },
        wifi_ckpt,
    )
    net = CausalFusionNet(
        wifi_config={"pretrained_path": None, "expected_split_protocol": "contiguous_guard", "freeze": True, "use_attention": True},
        video_config={"pretrained_list": video_ckpts, "expected_split_protocol": "contiguous_guard", "freeze": True, "use_attention": True},
        fusion_config={"fusion_video_scheme": 3, "video_indices": [3, 5, 4, 2, 1], "output_size": 5},
        causal_k=5,
        kernel_type="identity",
        wifi_pretrain_path=str(wifi_ckpt),
    )
    lit = FusionLitModule(net=net, optimizer=None, scheduler=None, compile=False)
    lit.set_train_seed(17, explicit=True)
    lit.set_data_contract(
        {
            "wifi_file": BS1_NAME,
            "causal_window_k": 5,
            "drop_incomplete_train_prefix": True,
            "max_k_ref": 30,
            "inherent_wifi_window_s": 30,
            "split_protocol": "contiguous_guard",
            "fusion_video_scheme": 3,
            "video_list": [3, 5, 4, 2, 1],
        }
    )
    fusion_ckpt = tmp_path / "id_k5_train.ckpt"
    payload: Dict[str, Any] = {"state_dict": lit.state_dict()}
    lit.on_save_checkpoint(payload)
    torch.save(payload, fusion_ckpt)

    vid_list_ov = "model.net.video_config.pretrained_list=[" + ",".join(
        f'"{Path(p).as_posix()}"' for p in video_ckpts
    ) + "]"
    torch.manual_seed(1)
    rep1 = evaluate_fusion_ckpt_m02(
        ckpt_path=str(fusion_ckpt),
        experiment="proto_b_m02_causal",
        overrides=[
            f"data.data_dir={data_dir.as_posix()}",
            "data.batch_size=64",
            "data.shuffle_train=true",
            f"model.net.wifi_pretrain_path={wifi_ckpt.as_posix()}",
            vid_list_ov,
        ],
        split="train",
        device_arg="cpu",
    )
    torch.manual_seed(999)
    rep2 = evaluate_fusion_ckpt_m02(
        ckpt_path=str(fusion_ckpt),
        experiment="proto_b_m02_causal",
        overrides=[
            f"data.data_dir={data_dir.as_posix()}",
            "data.batch_size=64",
            "data.shuffle_train=true",
            f"model.net.wifi_pretrain_path={wifi_ckpt.as_posix()}",
            vid_list_ov,
        ],
        split="train",
        device_arg="cpu",
    )
    assert rep1["eval_indices_count"] == 1216 - 29
    assert rep1["peak_lag_signal"] == -lag_s
    assert rep2["peak_lag_signal"] == -lag_s
    assert rep1["TotalMAE"] == pytest.approx(rep2["TotalMAE"], rel=1e-7, abs=1e-7)
    assert rep1["seed"] == 17


# ---------------------------------------------------------------------------
# 7. Codex R2 regression tests (P1-1 resume seed, P1-2 camera order & protocol)
# ---------------------------------------------------------------------------
def _make_r2_train_cfg(
    data_dir: Path,
    out_dir: Path,
    wifi_ckpt: Path,
    video_ckpts: List[str],
    extra_overrides: List[str],
    max_epochs: int = 1,
    ckpt_path: str = None,
    fusion_video_scheme: int = 3,
):
    config_dir = str(ROOT / "configs")
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=["experiment=proto_b_m02_causal", "~logger"] + extra_overrides,
        )
    with open_dict(cfg):
        cfg.paths.root_dir = str(ROOT)
        cfg.paths.output_dir = str(out_dir)
        cfg.paths.log_dir = str(out_dir)
        cfg.data.data_dir = str(data_dir)
        cfg.data.batch_size = 8
        cfg.data.num_workers = 0
        cfg.data.causal_window_k = 5
        cfg.data.fusion_video_scheme = int(fusion_video_scheme)
        cfg.model.net.fusion_config.fusion_video_scheme = int(fusion_video_scheme)
        cfg.model.net.kernel_type = "learned_signed_fir"
        cfg.model.net.wifi_pretrain_path = str(wifi_ckpt)
        cfg.model.net.video_config.pretrained_list = video_ckpts
        cfg.trainer.accelerator = "cpu"
        cfg.trainer.devices = 1
        cfg.trainer.min_epochs = 1
        cfg.trainer.max_epochs = max_epochs
        cfg.trainer.limit_train_batches = 1
        cfg.trainer.limit_val_batches = 1
        cfg.trainer.limit_test_batches = 1
        cfg.test = True
        cfg.extras.print_config = False
        cfg.extras.enforce_tags = False
        cfg.ckpt_path = ckpt_path
    HydraConfig().set_config(cfg)
    return cfg


def test_r2_p1_1_resume_effective_seed_consistency(tmp_path: Path, monkeypatch) -> None:
    import gc
    import os
    import lightning as L
    from src.train import train

    data_dir, _, _ = _create_synthetic_adca_dir(
        tmp_path, lag_s=5, write_videos=True, cameras=(3,)
    )
    video_ckpts = _write_fake_video_proto_b_ckpts(tmp_path / "vid_r2_s", cameras=(3,))
    k_fir = CausalTemporalKernel(causal_k=5, kernel_type="learned_signed_fir")
    wifi_ckpt = tmp_path / "wifi_fir_k5.pth"
    torch.save(
        {
            "split_protocol": "contiguous_guard",
            "kernel_type": "learned_signed_fir",
            "causal_k": 5,
            "kernel_nonneg_output": False,
            "kernel_state_dict": k_fir.state_dict(),
            "wifi_backbone_state_dict": DetectionLeNet(output_size=5, use_attention=True).state_dict(),
        },
        wifi_ckpt,
    )

    def _assert_pure_primitives(obj: Any) -> None:
        if obj is None or isinstance(obj, (bool, int, float, str)):
            return
        if isinstance(obj, list):
            for item in obj:
                _assert_pure_primitives(item)
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                assert isinstance(k, str)
                _assert_pure_primitives(v)
            return
        raise AssertionError(f"Non-primitive value in m02_contract: {type(obj)} ({obj!r})")

    def _run_and_read_seed(out_dir: Path, overrides: List[str], max_epochs: int, ckpt_path=None):
        cfg = _make_r2_train_cfg(
            data_dir,
            out_dir,
            wifi_ckpt,
            video_ckpts,
            overrides,
            max_epochs=max_epochs,
            ckpt_path=ckpt_path,
            fusion_video_scheme=1,
        )
        assert cfg.test is True
        cfg_seed_before = cfg.seed
        metrics, obj = train(cfg)
        assert "test/total_mae" in metrics
        cfg_seed_after = cfg.seed
        del obj
        gc.collect()
        ckpt = out_dir / "checkpoints" / "last.ckpt"
        raw = torch.load(ckpt, map_location="cpu", weights_only=False)
        contract = raw["m02_contract"]
        _assert_pure_primitives(contract)
        saved_seed = contract["train_seed"]
        del raw
        gc.collect()
        return cfg_seed_before, cfg_seed_after, saved_seed, ckpt

    # Fresh run with explicit seed=77
    _, _, s77, ckpt_77 = _run_and_read_seed(tmp_path / "run_seed77", ["seed=77"], max_epochs=1)
    assert s77 == 77

    # Resume from seed=77 ckpt WITHOUT seed override (Hydra default cfg.seed=42)
    b, a, s_res77, ckpt_res77 = _run_and_read_seed(
        tmp_path / "resume_seed77", [], max_epochs=2, ckpt_path=str(ckpt_77)
    )
    assert b == 42  # confirm default was 42 before train() resolved resume seed
    assert a == 77
    assert torch.initial_seed() == 77
    assert os.environ.get("PL_GLOBAL_SEED") == "77"
    assert s_res77 == 77
    ckpt_res77.unlink(missing_ok=True)

    # Resume from seed=77 WITH explicit seed=0 override
    _, a0, s_res0, ckpt_res0 = _run_and_read_seed(
        tmp_path / "resume_seed0", ["seed=0"], max_epochs=2, ckpt_path=str(ckpt_77)
    )
    assert a0 == 0
    assert torch.initial_seed() == 0
    assert os.environ.get("PL_GLOBAL_SEED") == "0"
    assert s_res0 == 0
    ckpt_res0.unlink(missing_ok=True)

    # Spy on L.seed_everything to verify seed=None never invokes seed_everything(42)
    seed_calls: List[Any] = []
    real_seed_everything = L.seed_everything

    def _spy_seed(seed=None, workers=False):
        seed_calls.append(seed)
        return real_seed_everything(seed, workers=workers)

    monkeypatch.setattr(L, "seed_everything", _spy_seed)

    # Fresh run with explicit seed=null
    os.environ["PL_GLOBAL_SEED"] = "42"
    _, _, s_none, ckpt_none = _run_and_read_seed(
        tmp_path / "run_seed_none", ["seed=null"], max_epochs=1
    )
    assert seed_calls == []
    assert "PL_GLOBAL_SEED" not in os.environ
    assert s_none is None

    # Resume from seed=None ckpt WITHOUT seed override (stale PL_GLOBAL_SEED="42" planted)
    os.environ["PL_GLOBAL_SEED"] = "42"
    _, a_rn, s_res_none, ckpt_res_none = _run_and_read_seed(
        tmp_path / "resume_seed_none", [], max_epochs=2, ckpt_path=str(ckpt_none)
    )
    assert seed_calls == []
    assert a_rn is None
    assert "PL_GLOBAL_SEED" not in os.environ
    assert s_res_none is None
    ckpt_res_none.unlink(missing_ok=True)
    ckpt_none.unlink(missing_ok=True)

    # Resume from seed=77 WITH explicit seed=null override
    os.environ["PL_GLOBAL_SEED"] = "42"
    _, a_r77n, s_res77_null, ckpt_res77_null = _run_and_read_seed(
        tmp_path / "resume_seed77_null", ["seed=null"], max_epochs=2, ckpt_path=str(ckpt_77)
    )
    assert seed_calls == []
    assert a_r77n is None
    assert "PL_GLOBAL_SEED" not in os.environ
    assert s_res77_null is None
    ckpt_res77_null.unlink(missing_ok=True)
    ckpt_77.unlink(missing_ok=True)


def test_r2_p1_2_video_indices_recovery_and_cross_protocol_resume_guard(tmp_path: Path) -> None:
    import argparse
    from src.train import train

    data_dir, _, _ = _create_synthetic_adca_dir(
        tmp_path, lag_s=5, write_videos=True, cameras=(2, 3, 4, 5)
    )
    video_ckpts = _write_fake_video_proto_b_ckpts(tmp_path / "vid_r2_c", cameras=(1, 2, 3, 4, 5))
    k_fir = CausalTemporalKernel(causal_k=5, kernel_type="learned_signed_fir")
    wifi_ckpt = tmp_path / "wifi_fir_k5_c.pth"
    torch.save(
        {
            "split_protocol": "contiguous_guard",
            "kernel_type": "learned_signed_fir",
            "causal_k": 5,
            "kernel_nonneg_output": False,
            "kernel_state_dict": k_fir.state_dict(),
            "wifi_backbone_state_dict": DetectionLeNet(output_size=5, use_attention=True).state_dict(),
        },
        wifi_ckpt,
    )

    custom_vidx = [2, 5, 4, 3, 1]
    net_custom = CausalFusionNet(
        wifi_config={"pretrained_path": None, "expected_split_protocol": "contiguous_guard", "freeze": True, "use_attention": True},
        video_config={"pretrained_list": video_ckpts, "expected_split_protocol": "contiguous_guard", "freeze": True, "use_attention": True},
        fusion_config={"fusion_video_scheme": 3, "video_indices": custom_vidx, "output_size": 5},
        causal_k=5,
        kernel_type="learned_signed_fir",
        wifi_pretrain_path=str(wifi_ckpt),
    )
    lit_custom = FusionLitModule(net=net_custom, optimizer=None, scheduler=None, compile=False)
    lit_custom.set_train_seed(31, explicit=True)
    lit_custom.set_data_contract(
        {
            "wifi_file": BS1_NAME,
            "causal_window_k": 5,
            "drop_incomplete_train_prefix": True,
            "max_k_ref": 30,
            "inherent_wifi_window_s": 30,
            "split_protocol": "contiguous_guard",
            "fusion_video_scheme": 3,
            "video_indices": custom_vidx,
        }
    )
    ckpt_custom = tmp_path / "custom_vidx.ckpt"
    payload_custom: Dict[str, Any] = {"state_dict": lit_custom.state_dict()}
    lit_custom.on_save_checkpoint(payload_custom)
    torch.save(payload_custom, ckpt_custom)
    assert payload_custom["m02_contract"]["data"]["video_indices"] == custom_vidx

    vid_list_ov = "model.net.video_config.pretrained_list=[" + ",".join(
        f'"{Path(p).as_posix()}"' for p in video_ckpts
    ) + "]"
    base_ovs = [
        f"data.data_dir={data_dir.as_posix()}",
        "data.batch_size=128",
        f"model.net.wifi_pretrain_path={wifi_ckpt.as_posix()}",
        vid_list_ov,
    ]

    # Without explicit video_list / video_indices override, BOTH evaluators auto-restore [2, 5, 4, 3, 1]
    rep_m02 = evaluate_fusion_ckpt_m02(
        ckpt_path=str(ckpt_custom),
        experiment="proto_b_m02_causal",
        overrides=base_ovs,
        split="test",
        device_arg="cpu",
    )
    assert rep_m02["seen_cameras"] == [2, 5, 4]
    assert rep_m02["unseen_zones"] == ["S1", "S3"]

    ns_off = argparse.Namespace(
        ckpt=str(ckpt_custom),
        config_name="train.yaml",
        experiment="proto_b_m02_causal",
        override=base_ovs,
        split="test",
        device="cpu",
        save_preds_npz=None,
    )
    rep_off = evaluate_fusion_ckpt(ns_off)
    assert rep_off["video_list"] == custom_vidx
    assert rep_off["seen_cameras"] == [2, 5, 4]
    assert rep_off["unseen_zones"] == ["S1", "S3"]

    # Explicit conflicting video_list / video_indices / scheme / split_protocol must be rejected
    for bad_ov in (
        "data.video_list=[3,5,4,2,1]",
        "model.net.fusion_config.video_indices=[3,5,4,2,1]",
        "data.fusion_video_scheme=2",
        "data.split_protocol=legacy_swap",
    ):
        with pytest.raises(ValueError, match="m02_contract data conflict"):
            evaluate_fusion_ckpt_m02(
                ckpt_path=str(ckpt_custom),
                experiment="proto_b_m02_causal",
                overrides=base_ovs + [bad_ov],
                split="test",
                device_arg="cpu",
            )
        ns_bad = argparse.Namespace(**{**vars(ns_off), "override": base_ovs + [bad_ov]})
        with pytest.raises(ValueError, match="m02_contract data conflict"):
            evaluate_fusion_ckpt(ns_bad)

    # Cross-protocol resume (legacy_swap ckpt -> contiguous_guard) must be rejected loudly
    lit_legacy_proto = FusionLitModule(net=net_custom, optimizer=None, scheduler=None, compile=False)
    lit_legacy_proto.set_train_seed(31, explicit=True)
    lit_legacy_proto.set_data_contract(
        {
            "wifi_file": BS1_NAME,
            "causal_window_k": 5,
            "drop_incomplete_train_prefix": True,
            "max_k_ref": 30,
            "inherent_wifi_window_s": 30,
            "split_protocol": "legacy_swap",
            "fusion_video_scheme": 3,
            "video_indices": custom_vidx,
        }
    )
    ckpt_legacy_proto = tmp_path / "legacy_swap.ckpt"
    legacy_payload: Dict[str, Any] = {
        "state_dict": lit_legacy_proto.state_dict(),
        "pytorch-lightning_version": "2.6.0",
        "epoch": 0,
        "global_step": 1,
    }
    lit_legacy_proto.on_save_checkpoint(legacy_payload)
    torch.save(legacy_payload, ckpt_legacy_proto)

    # Direct on_load_checkpoint guard for split_protocol and video_indices
    with pytest.raises(ValueError, match="split_protocol"):
        lit_custom.on_load_checkpoint(legacy_payload)

    lit_diff_vidx = FusionLitModule(net=net_custom, optimizer=None, scheduler=None, compile=False)
    lit_diff_vidx.set_data_contract(
        {
            "wifi_file": BS1_NAME,
            "causal_window_k": 5,
            "inherent_wifi_window_s": 30,
            "split_protocol": "contiguous_guard",
            "fusion_video_scheme": 3,
            "video_indices": [3, 5, 4, 2, 1],
        }
    )
    with pytest.raises(ValueError, match="video_indices"):
        lit_diff_vidx.on_load_checkpoint(payload_custom)

    # End-to-end src.train.train() resume guard rejects legacy_swap -> contiguous_guard
    cfg_bad_resume = _make_r2_train_cfg(
        data_dir,
        tmp_path / "bad_resume_proto",
        wifi_ckpt,
        video_ckpts,
        ["data.video_list=[2,5,4,3,1]", "model.net.fusion_config.video_indices=[2,5,4,3,1]"],
        max_epochs=2,
        ckpt_path=str(ckpt_legacy_proto),
    )
    with pytest.raises(ValueError, match="split_protocol"):
        train(cfg_bad_resume)
