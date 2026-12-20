"""Self-contained test suite for HDANet ICME Route 1 (synthetic tensors, <60s)."""

from __future__ import annotations

import ast
import inspect
import json
import math
import sys
from functools import partial
from pathlib import Path
from typing import Dict, List, Tuple

import lightning as L
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.eval_r1_degradation_grid import (
    compute_auroc,
    compute_spearman_rho,
    make_fusion_runner,
    make_unimodal_and_simple_avg_runners,
    resolve_single_cam_v3_slot,
    run_degradation_grid_evaluation,
    validate_checkpoint_eval_contract,
)
from src.data import sensor_corruptions as sc
from src.data.fusion_datamodule import (
    PROTOCOL_B_GUARD_BLOCKS,
    blocks_to_indices,
    get_protocol_b_splits,
)
from src.data.sensor_corruptions import (
    CUTOUT_SWEEP_FRACS,
    LOWLIGHT_SWEEP_GAMMAS,
    MOTION_BLUR_SWEEP_KERNELS,
    apply_cutout_fixed,
    apply_test_visual_regime,
    apply_train_corruption,
    apply_unseen_blackout,
    apply_unseen_lowlight,
    apply_unseen_motion_blur,
    from_rgb01,
    resolve_freeze_source_indices,
    to_rgb01,
)
from src.models.components.detection_lenet import DetectionLeNet
from src.models.components.detection_resnet import DetectionResNet34
from src.models.components.fusion_net import FusionNet, FusionNetMatchedNoWiFi
from src.models.components.heteroscedastic_fusion import (
    DetGateFusionNet,
    HeteroBayesFusionNet,
    bayesian_inverse_variance_fusion,
    compute_visual_quality_cues,
    compute_wifi_quality_cues,
)
from src.models.hetero_bayes_module import (
    DetGateLitModule,
    HeteroBayesLitModule,
    beta_nll_loss,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_fake_proto_b_ckpts(
    out_dir: Path, cameras: Tuple[int, ...] = (1, 2, 3, 4, 5)
) -> Tuple[str, List[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wifi_path = out_dir / "wifi_lenet_sa_proto_b.pth"
    wifi_sd = DetectionLeNet(output_size=5, use_attention=True).state_dict()
    torch.save(
        {"model": wifi_sd, "split_protocol": "contiguous_guard", "modality": "wifi"},
        wifi_path,
    )
    video_paths: List[str] = []
    resnet_sd = DetectionResNet34(output_size=1, use_attention=True).state_dict()
    for cam_id in cameras:
        vp = out_dir / f"video_resnet_v{cam_id}_proto_b.pth"
        torch.save(
            {
                "model": resnet_sd,
                "split_protocol": "contiguous_guard",
                "modality": "video",
                "camera_id": cam_id,
            },
            vp,
        )
        video_paths.append(str(vp))
    return str(wifi_path), video_paths


def _make_cfgs(wifi_ckpt: str, video_ckpts: List[str], scheme: int = 3) -> Tuple[Dict, Dict, Dict]:
    wifi_cfg = {
        "pretrained_path": wifi_ckpt,
        "freeze": True,
        "use_attention": True,
        "expected_split_protocol": "contiguous_guard",
    }
    video_cfg = {
        "pretrained_list": video_ckpts,
        "freeze": True,
        "use_attention": True,
        "expected_split_protocol": "contiguous_guard",
    }
    fusion_cfg = {
        "fusion_video_scheme": scheme,
        "video_indices": [3, 5, 4, 2, 1],
        "output_size": 5,
    }
    return wifi_cfg, video_cfg, fusion_cfg


def _make_textured_rgb(batch: int = 4, num_cams: int = 3, h: int = 80, w: int = 160) -> torch.Tensor:
    """Create textured synthetic images in physical [0, 1] RGB (high gradient & contrast)."""
    yy = torch.linspace(0.0, 1.0, h).view(1, 1, h, 1)
    xx = torch.linspace(0.0, 1.0, w).view(1, 1, 1, w)
    # Mix multi-frequency sinusoids and checkerboards so blur/lowlight/cutout respond cleanly
    pattern = 0.5 + 0.25 * torch.sin(xx * 24.0) * torch.cos(yy * 18.0)
    checker = ((torch.arange(h).view(h, 1) // 4 + torch.arange(w).view(1, w) // 4) % 2).float()
    base = torch.clamp(0.65 * pattern + 0.35 * checker.view(1, 1, h, w), 0.1, 0.95)
    rgb = base.repeat(batch, num_cams * 3, 1, 1)
    return rgb


def _make_synthetic_wifi(batch: int = 4, h: int = 140, w: int = 80, seed: int = 7) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    yy = torch.linspace(0, 1, h).view(1, 1, h, 1)
    xx = torch.linspace(0, 1, w).view(1, 1, 1, w)
    maps = []
    for _ in range(batch):
        cy = float(torch.rand(1, generator=gen).item())
        cx = float(torch.rand(1, generator=gen).item())
        blob = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 0.015) * 0.5
        maps.append(blob)
    return torch.cat(maps, dim=0)


class _PairDataset(TensorDataset):
    """Yields ``((wifi, video), targets)`` matching FusionDataModule."""

    def __getitem__(self, idx: int):
        w, v, y = super().__getitem__(idx)
        return (w, v), y


# ---------------------------------------------------------------------------
# 1. Normalization round-trip & physical [0, 1] bounds
# ---------------------------------------------------------------------------
def test_normalization_round_trip_and_bounds() -> None:
    video = _make_textured_rgb(batch=3, num_cams=3)

    for mode in ("none", "imagenet", "unit255"):
        encoded = from_rgb01(video, norm_mode=mode)
        decoded = to_rgb01(encoded, norm_mode=mode)
        diff = float((decoded - video).abs().max().item())
        assert diff < 1e-5, f"Round-trip failed for mode={mode}: max_diff={diff}"

        # All corruptions must stay strictly within [0, 1] in physical RGB space
        c_cut = to_rgb01(
            apply_cutout_fixed(encoded, area_frac=0.5, camera_slots=[0], norm_mode=mode),
            norm_mode=mode,
            clamp=False,
        )
        c_low = to_rgb01(
            apply_unseen_lowlight(encoded, gamma=4.0, camera_slots=[0, 1], norm_mode=mode),
            norm_mode=mode,
            clamp=False,
        )
        c_blur = to_rgb01(
            apply_unseen_motion_blur(encoded, kernel_size=17, camera_slots=[0], norm_mode=mode),
            norm_mode=mode,
            clamp=False,
        )
        c_blk = to_rgb01(
            apply_unseen_blackout(encoded, mode="black", camera_slots=[2], norm_mode=mode),
            norm_mode=mode,
            clamp=False,
        )
        for name, t in (("cutout", c_cut), ("lowlight", c_low), ("blur", c_blur), ("blackout", c_blk)):
            assert float(t.min().item()) >= -1e-5, f"{name} ({mode}) < 0: {t.min().item()}"
            assert float(t.max().item()) <= 1.0 + 1e-5, f"{name} ({mode}) > 1: {t.max().item()}"

    # Training corruption preserves [0, 1] RGB bounds and produces identical results for same seed
    wifi = _make_synthetic_wifi(batch=8)
    video8 = _make_textured_rgb(batch=8, num_cams=3)
    w1, v1 = apply_train_corruption(wifi, video8, corrupt_prob=1.0, wifi_corrupt_prob=1.0, seed=99)
    w2, v2 = apply_train_corruption(wifi, video8, corrupt_prob=1.0, wifi_corrupt_prob=1.0, seed=99)
    assert torch.equal(w1, w2)
    assert torch.equal(v1, v2)
    assert float(v1.min().item()) >= 0.0 and float(v1.max().item()) <= 1.0
    assert float(w1.min().item()) >= 0.0

    # Verify freeze_lag30 clamping at t < 30 and exact shift at t >= 30
    seq = torch.arange(40, dtype=torch.float32).view(40, 1, 1, 1).repeat(1, 9, 4, 4) / 40.0
    frozen = apply_unseen_blackout(seq, mode="freeze_lag30", lag=30, camera_slots=[0])
    assert torch.equal(frozen[:30, :3], seq[0:1, :3].expand(30, -1, -1, -1))
    assert torch.equal(frozen[30:, :3], seq[:10, :3])
    # Unselected camera slots stay untouched
    assert torch.equal(frozen[:, 3:], seq[:, 3:])


# ---------------------------------------------------------------------------
# 2. Strict SEEN vs UNSEEN isolation
# ---------------------------------------------------------------------------
def test_strict_seen_vs_unseen_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*args, **kwargs):
        raise AssertionError("UNSEEN test corruption MUST NOT be called during training!")

    monkeypatch.setattr(sc, "apply_unseen_lowlight", _boom)
    monkeypatch.setattr(sc, "apply_unseen_motion_blur", _boom)
    monkeypatch.setattr(sc, "apply_unseen_blackout", _boom)
    monkeypatch.setattr(sc, "apply_test_visual_regime", _boom)

    src_text = inspect.getsource(apply_train_corruption).lower()
    for forbidden in ("lowlight", "motion_blur", "blackout", "freeze_lag30", "r1_desmaps_raps"):
        assert forbidden not in src_text, f"Forbidden token {forbidden!r} found in apply_train_corruption"

    wifi = _make_synthetic_wifi(batch=64)
    video = _make_textured_rgb(batch=64, num_cams=3)
    w_c, v_c, meta = apply_train_corruption(
        wifi,
        video,
        corrupt_prob=0.4,
        wifi_corrupt_prob=0.25,
        seed=42,
        return_metadata=True,
    )
    assert w_c.shape == wifi.shape and v_c.shape == video.shape
    combos = {
        (op is not None, bool(wc))
        for op, wc in zip(meta["visual_ops"], meta["wifi_corrupted"])
    }
    assert combos == {(False, False), (True, False), (False, True), (True, True)}
    for op in meta["visual_ops"]:
        assert op in (None, "cutout", "gauss_noise")
    for cams in meta["visual_cams"]:
        assert len(cams) <= 2


# ---------------------------------------------------------------------------
# 3. Quality cue monotonicity & zero-input safety
# ---------------------------------------------------------------------------
def test_quality_cues_monotonicity_and_zero_safety() -> None:
    video = _make_textured_rgb(batch=4, num_cams=3)

    # Low-light: luma_mean strictly decreases, dark_pixel_frac strictly increases
    low_means = []
    low_darks = []
    for g in LOWLIGHT_SWEEP_GAMMAS:
        deg = apply_unseen_lowlight(video, gamma=g, camera_slots=[0], seed=123)
        cues = compute_visual_quality_cues(deg[:, :3]).mean(dim=0)
        low_means.append(float(cues[0].item()))
        low_darks.append(float(cues[4].item()))
    assert all(low_means[i] > low_means[i + 1] for i in range(len(low_means) - 1)), low_means
    assert all(low_darks[i] <= low_darks[i + 1] for i in range(len(low_darks) - 1)), low_darks
    assert low_darks[-1] > low_darks[0]

    # Motion blur: laplacian_energy and sobel_grad_mean strictly decrease
    blur_lap = []
    blur_sobel = []
    for k in MOTION_BLUR_SWEEP_KERNELS:
        deg = apply_unseen_motion_blur(video, kernel_size=k, camera_slots=[0])
        cues = compute_visual_quality_cues(deg[:, :3]).mean(dim=0)
        blur_lap.append(float(cues[2].item()))
        blur_sobel.append(float(cues[3].item()))
    assert all(blur_lap[i] > blur_lap[i + 1] for i in range(len(blur_lap) - 1)), blur_lap
    assert all(blur_sobel[i] > blur_sobel[i + 1] for i in range(len(blur_sobel) - 1)), blur_sobel

    # Cutout (zero fill): luma_mean strictly decreases across sweep
    cut_means = []
    for f in CUTOUT_SWEEP_FRACS:
        deg = apply_cutout_fixed(video, area_frac=f, camera_slots=[0], fill_mode="zero", mode="center")
        cues = compute_visual_quality_cues(deg[:, :3]).mean(dim=0)
        cut_means.append(float(cues[0].item()))
    assert all(cut_means[i] > cut_means[i + 1] for i in range(len(cut_means) - 1)), cut_means

    # Blackout: finite, zero mean/std, dark_pixel_frac == 1.0
    blk = apply_unseen_blackout(video, mode="black", camera_slots=[0])
    blk_cues = compute_visual_quality_cues(blk[:, :3])
    assert torch.isfinite(blk_cues).all()
    assert torch.allclose(blk_cues[:, 0], torch.zeros(4))
    assert torch.allclose(blk_cues[:, 1], torch.zeros(4))
    assert torch.allclose(blk_cues[:, 4], torch.ones(4))

    # WiFi cues: zero map is safe (no NaN/Inf, entropy == 0)
    zero_wifi = torch.zeros((2, 1, 140, 80))
    zc = compute_wifi_quality_cues(zero_wifi)
    assert torch.isfinite(zc).all()
    assert torch.allclose(zc, torch.zeros_like(zc))

    # Attenuated WiFi drops log_mass
    wifi = _make_synthetic_wifi(batch=2)
    c_hi = compute_wifi_quality_cues(wifi)
    c_lo = compute_wifi_quality_cues(wifi * 0.25)
    assert torch.all(c_lo[:, 0] < c_hi[:, 0])


# ---------------------------------------------------------------------------
# 4. Frozen backbones, param budget parity, numerical stability, fusion limits
# ---------------------------------------------------------------------------
def test_models_freeze_parity_stability_and_fusion_limits(tmp_path: Path) -> None:
    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)

    hb = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg)
    dg = DetGateFusionNet(wifi_cfg, video_cfg, fusion_cfg)

    hb_trainable = sum(p.numel() for p in hb.parameters() if p.requires_grad)
    dg_trainable = sum(p.numel() for p in dg.parameters() if p.requires_grad)
    assert hb_trainable < 500_000
    assert dg_trainable < 500_000
    assert hb_trainable == dg_trainable, f"Param mismatch: {hb_trainable} vs {dg_trainable}"

    # Verify eval lock persists across train() calls and all backbone params are frozen
    for model in (hb, dg):
        model.train()
        assert model.lenet.training is False
        assert all(not p.requires_grad for p in model.lenet.parameters())
        for resnet in model.resnet_models:
            assert resnet.training is False
            assert all(not p.requires_grad for p in resnet.parameters())

    # Fit cue stats on clean synthetic train dataloader and verify buffer persistence
    wifi = _make_synthetic_wifi(batch=6)
    video = _make_textured_rgb(batch=6, num_cams=3)
    targets = torch.rand(6, 5) * 10.0
    dl = DataLoader(_PairDataset(wifi, video, targets), batch_size=3, shuffle=False)
    hb.fit_cue_stats(dl)
    assert bool(hb.cue_stats_fitted.item()) is True
    assert torch.isfinite(hb.vis_cue_mean).all() and torch.isfinite(hb.vis_cue_std).all()
    assert torch.isfinite(hb.wifi_cue_mean).all() and torch.isfinite(hb.wifi_cue_std).all()

    # Check state_dict reload preserves cue stats
    hb2 = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg)
    hb2.load_state_dict(hb.state_dict(), strict=True)
    assert bool(hb2.cue_stats_fitted.item()) is True
    assert torch.equal(hb2.vis_cue_mean, hb.vis_cue_mean)

    # Check use_alpha_calib=False forces alpha_t == 1.0 and mu_w_cal == mu_w
    hb_no_alpha = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg, use_alpha_calib=False)
    out_na = hb_no_alpha.forward_dict((wifi[:2], video[:2]))
    assert torch.allclose(out_na["alpha_t"], torch.ones(2, 1))
    assert torch.equal(out_na["mu_w_cal"], out_na["mu_w"])

    # Check use_quality_cues=False builds and runs cleanly
    hb_no_cues = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg, use_quality_cues=False)
    assert hb_no_cues((wifi[:2], video[:2])).shape == (2, 5)

    # Closed-form Bayesian fusion limits & extreme variance stability
    mu_v = torch.tensor([[10.0, 20.0, 30.0]])
    mu_w = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
    # Case 1: visual variance huge (tau_v -> 0) => preds approach mu_w
    preds_w, lv_w, w_vis_w = bayesian_inverse_variance_fusion(
        mu_v, torch.full((1, 3), 100.0), mu_w, torch.full((1, 5), -100.0), [2, 4, 3]
    )
    assert torch.isfinite(preds_w).all() and torch.isfinite(lv_w).all()
    assert torch.all(w_vis_w < 1e-3)
    assert torch.allclose(preds_w, mu_w, atol=1e-2)

    # Case 2: WiFi variance huge (tau_w -> 0) => visible preds approach mu_v, blind stay mu_w
    preds_v, lv_v, w_vis_v = bayesian_inverse_variance_fusion(
        mu_v, torch.full((1, 3), -100.0), mu_w, torch.full((1, 5), 100.0), [2, 4, 3]
    )
    assert torch.isfinite(preds_v).all() and torch.isfinite(lv_v).all()
    assert torch.all(w_vis_v > 1.0 - 1e-3)
    assert torch.allclose(preds_v[:, [2, 4, 3]], mu_v, atol=1e-2)
    assert torch.allclose(preds_v[:, [0, 1]], mu_w[:, [0, 1]], atol=1e-5)

    # Check BN running stats never drift during a backward+step on HeteroBayes
    bn_before = {
        n: (m.running_mean.clone(), m.running_var.clone())
        for n, m in hb.named_modules()
        if isinstance(m, nn.BatchNorm2d)
    }
    assert len(bn_before) > 0
    lit = HeteroBayesLitModule(
        hb, optimizer=lambda params: torch.optim.Adam(params, lr=1e-3)
    )
    lit.train()
    opt = torch.optim.Adam([p for p in lit.parameters() if p.requires_grad], lr=1e-3)
    loss = lit.training_step(((wifi[:2], video[:2]), targets[:2]), 0)
    loss.backward()
    opt.step()
    for n, m in hb.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            assert torch.equal(bn_before[n][0], m.running_mean)
            assert torch.equal(bn_before[n][1], m.running_var)


# ---------------------------------------------------------------------------
# 5. Beta-NLL gradient flow & DetGate pure L1 loss
# ---------------------------------------------------------------------------
def test_beta_nll_gradients_and_det_gate_pure_l1(tmp_path: Path) -> None:
    target = torch.tensor([[5.0, 2.0]])
    for beta in (0.0, 0.5, 1.0):
        mu = torch.tensor([[3.0, 4.0]], requires_grad=True)
        log_var = torch.tensor([[1.5, -1.0]], requires_grad=True)
        loss = beta_nll_loss(mu, log_var, target, beta=beta)
        loss.backward()
        assert torch.isfinite(loss)
        assert mu.grad is not None and torch.isfinite(mu.grad).all() and (mu.grad.abs() > 0).all()
        assert (
            log_var.grad is not None
            and torch.isfinite(log_var.grad).all()
            and (log_var.grad.abs() > 0).all()
        )
        if beta == 1.0:
            # With beta=1, sg(var) cancels var^-1 so dL/dmu matches MSE gradient (mu - y) / N
            expected = (mu.detach() - target) / target.numel()
            assert torch.allclose(mu.grad, expected, atol=1e-5)

    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts)
    dg = DetGateFusionNet(wifi_cfg, video_cfg, fusion_cfg)
    dg_lit = DetGateLitModule(dg, optimizer=lambda params: torch.optim.Adam(params, lr=1e-3))
    wifi = _make_synthetic_wifi(batch=2)
    video = _make_textured_rgb(batch=2, num_cams=3)
    y = torch.rand(2, 5) * 5.0
    out = dg.forward_dict((wifi, video))
    loss, parts = dg_lit._compute_loss(out, y)
    assert list(parts.keys()) == ["fused_l1"]
    assert torch.equal(loss, torch.nn.functional.l1_loss(out["preds"], y))


# ---------------------------------------------------------------------------
# 6. End-to-end 1-epoch Lightning train + 2D grid eval determinism & schema
# ---------------------------------------------------------------------------
def test_e2e_lightning_train_and_grid_eval_determinism(tmp_path: Path) -> None:
    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)

    wifi_all = _make_synthetic_wifi(batch=6, seed=11)
    video_all = _make_textured_rgb(batch=6, num_cams=3)
    labels_all = torch.randint(0, 10, (6, 5)).float()
    gt_total_all = labels_all.sum(dim=1).numpy()

    tr_dl = DataLoader(_PairDataset(wifi_all[:4], video_all[:4], labels_all[:4]), batch_size=2)
    va_dl = DataLoader(_PairDataset(wifi_all[4:], video_all[4:], labels_all[4:]), batch_size=2)

    hb = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg)
    dg = DetGateFusionNet(wifi_cfg, video_cfg, fusion_cfg)
    hb_lit = HeteroBayesLitModule(
        hb,
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
        corrupt_prob=0.5,
        wifi_corrupt_prob=0.5,
    )
    dg_lit = DetGateLitModule(
        dg,
        optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
        corrupt_prob=0.5,
        wifi_corrupt_prob=0.5,
    )

    for lit in (hb_lit, dg_lit):
        trainer = L.Trainer(
            max_epochs=1,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
            num_sanity_val_steps=0,
        )
        trainer.fit(lit, train_dataloaders=tr_dl, val_dataloaders=va_dl)
        assert "val/mixed_sum_mae" in trainer.callback_metrics
        assert "val/clean_sum_mae" in trainer.callback_metrics
        assert "val/corrupt_sum_mae" in trainer.callback_metrics
        assert torch.isfinite(trainer.callback_metrics["val/mixed_sum_mae"])
        assert bool(lit.net.cue_stats_fitted.item()) is True

    # Build full baseline + Route 1 runner suite (B0_wifi, B0_vis, SimpleAvg, B1, B2, DetGate, HeteroBayes)
    b1 = FusionNet(wifi_cfg, video_cfg, fusion_cfg)
    b2 = FusionNetMatchedNoWiFi(wifi_cfg, video_cfg, fusion_cfg)
    unimodal_runners = make_unimodal_and_simple_avg_runners(
        hb.lenet,
        hb.resnet_models,
        video_list=fusion_cfg["video_indices"],
        fusion_video_scheme=3,
        device=torch.device("cpu"),
        batch_size=4,
    )
    runners = [
        *unimodal_runners.values(),
        make_fusion_runner("B1_hdanet", b1, device=torch.device("cpu"), batch_size=4),
        make_fusion_runner("B2_matched_nowifi", b2, device=torch.device("cpu"), batch_size=4),
        make_fusion_runner("DetGate", dg, device=torch.device("cpu"), batch_size=4),
        make_fusion_runner("HeteroBayes", hb, device=torch.device("cpu"), batch_size=4),
    ]

    wifi_by_regime = {
        "wifi_clean_14ap": wifi_all[4:],
        "unseen_r1_rap6": wifi_all[4:] * 0.6,
        "unseen_r1_rap10": wifi_all[4:] * 0.3,
    }
    kwargs = dict(
        wifi_by_regime=wifi_by_regime,
        video_clean=video_all[4:],
        targets=labels_all[4:].numpy(),
        gt_total_raw=gt_total_all[4:],
        runners=runners,
        video_list=fusion_cfg["video_indices"],
        fusion_video_scheme=3,
        eval_seed=12345,
    )
    rep1 = run_degradation_grid_evaluation(**kwargs)
    # Verify exact determinism on second run with identical seed (single_cam_v3 keeps test fast on CPU)
    rep2 = run_degradation_grid_evaluation(
        **{**kwargs, "scopes": {"single_cam_v3": [0]}}
    )

    # Verify JSON serializability & schema
    text1 = json.dumps(rep1)
    parsed = json.loads(text1)
    assert set(parsed.keys()) == {"meta", "visual_regimes", "wireless_regimes", "grid_2d", "calibration"}
    assert set(parsed["grid_2d"].keys()) == {"single_cam_v3", "all_cams"}
    assert len(parsed["grid_2d"]["single_cam_v3"]) == 12
    assert len(parsed["grid_2d"]["all_cams"]) == 12
    for model_name in ("B0_wifi", "B0_vis", "SimpleAvg", "B1_hdanet", "B2_matched_nowifi", "DetGate", "HeteroBayes"):
        cell = parsed["grid_2d"]["single_cam_v3"]["clean__wifi_clean_14ap"][model_name]
        for key in ("sum_zone_mae", "total_mae", "unseen_mae", "blind_sum_mae", "cancel_pct", "s1_mae", "s5_mae"):
            assert key in cell and np.isfinite(cell[key])
    assert "HeteroBayes" in parsed["calibration"]["single_cam_v3"]
    assert set(parsed["calibration"]["single_cam_v3"]["HeteroBayes"].keys()) == {
        "unseen_lowlight",
        "unseen_motion_blur",
        "cutout",
        "unseen_blackout",
    }

    # Exact determinism: max_abs_diff == 0.0 across identical seeds
    max_diff = 0.0
    for scope in ("single_cam_v3",):
        for cell_k, models_d in rep2["grid_2d"][scope].items():
            for m_k, metrics_d in models_d.items():
                for metric_k in ("sum_zone_mae", "total_mae", "unseen_mae", "blind_sum_mae", "cancel_ratio"):
                    diff = abs(float(metrics_d[metric_k]) - float(rep1["grid_2d"][scope][cell_k][m_k][metric_k]))
                    max_diff = max(max_diff, diff)
    assert max_diff == 0.0, f"Non-deterministic grid evaluation: max_abs_diff={max_diff}"

    # Pure SciPy AUROC & Spearman sanity check
    assert compute_auroc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0, 0, 1, 1])) == pytest.approx(1.0)
    assert compute_auroc(np.array([0.9, 0.8, 0.2, 0.1]), np.array([0, 0, 1, 1])) == pytest.approx(0.0)
    assert compute_auroc(np.array([0.5, 0.5, 0.5, 0.5]), np.array([0, 0, 1, 1])) == pytest.approx(0.5)
    assert compute_spearman_rho(np.array([1.0, 2.0, 3.0, 4.0]), np.array([1, 2, 3, 4])) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 7. No forbidden imports (cv2 / sklearn) & Hydra config compose checks
# ---------------------------------------------------------------------------
def test_no_cv2_or_sklearn_imports() -> None:
    targets = [
        ROOT / "src" / "data" / "sensor_corruptions.py",
        ROOT / "src" / "models" / "components" / "heteroscedastic_fusion.py",
        ROOT / "src" / "models" / "hetero_bayes_module.py",
        ROOT / "scripts" / "eval_r1_degradation_grid.py",
        ROOT / "tests" / "test_r1_heteroscedastic.py",
    ]
    forbidden = {"cv2", "sklearn", "scikit-learn"}
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden, f"Forbidden import {alias.name!r} in {path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden, f"Forbidden import-from {node.module!r} in {path}"


def test_hydra_configs_compose_and_instantiate(tmp_path: Path) -> None:
    hydra = pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import open_dict

    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    config_dir = str(ROOT / "configs")

    for exp_name, expected_cls in (
        ("proto_b_r1_hetero_bayes", HeteroBayesLitModule),
        ("proto_b_r1_det_gate", DetGateLitModule),
    ):
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(
                config_name="train.yaml",
                overrides=[
                    f"experiment={exp_name}",
                    "data.wifi_file=des_maps_wifi_fz15_sigma2_bs1.mat",
                ],
            )
        assert cfg.data.wifi_file == "des_maps_wifi_fz15_sigma2_bs1.mat"
        assert cfg.data.split_protocol == "contiguous_guard"
        assert cfg.callbacks.model_checkpoint.monitor == "val/mixed_sum_mae"
        assert cfg.callbacks.early_stopping.monitor == "val/mixed_sum_mae"

        with open_dict(cfg):
            cfg.paths.root_dir = str(ROOT)
            cfg.model.net.wifi_config.pretrained_path = wifi_ckpt
            cfg.model.net.video_config.pretrained_list = video_ckpts

        dm = hydra.utils.instantiate(cfg.data)
        lit = hydra.utils.instantiate(cfg.model)
        assert isinstance(lit, expected_cls)
        assert dm.hparams.wifi_file == "des_maps_wifi_fz15_sigma2_bs1.mat"


# ---------------------------------------------------------------------------
# 8. Codex R1 regression tests (P0-1, P0-2, P1-1, P1-2, P1-3, P2-1, P2-2)
# ---------------------------------------------------------------------------
def test_p0_1_weights_only_checkpoint_fit_test_resume(tmp_path: Path) -> None:
    """Real OmegaConf ListConfig in milestones & datamodule hparams must round-trip under weights_only=True."""
    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)

    wifi_all = _make_synthetic_wifi(batch=4, seed=21)
    video_all = _make_textured_rgb(batch=4, num_cams=3)
    labels_all = torch.randint(0, 8, (4, 5)).float()

    class _OmegaConfDM(L.LightningDataModule):
        def __init__(self, video_list, video_save_names, split_protocol="contiguous_guard"):
            super().__init__()
            self.save_hyperparameters(logger=False)

        def train_dataloader(self):
            return DataLoader(_PairDataset(wifi_all[:2], video_all[:2], labels_all[:2]), batch_size=2)

        def val_dataloader(self):
            return DataLoader(_PairDataset(wifi_all[2:], video_all[2:], labels_all[2:]), batch_size=2)

        def test_dataloader(self):
            return DataLoader(_PairDataset(wifi_all[2:], video_all[2:], labels_all[2:]), batch_size=2)

    cfg = OmegaConf.create(
        {
            "milestones": [1],
            "video_list": [3, 5, 4, 2, 1],
            "video_save_names": ["orig", "roi", "crop", "fg", "fgm"],
        }
    )
    dm = _OmegaConfDM(video_list=cfg.video_list, video_save_names=cfg.video_save_names)

    seq_partial = partial(
        torch.optim.lr_scheduler.SequentialLR,
        schedulers=[
            partial(torch.optim.lr_scheduler.LinearLR, start_factor=0.5, end_factor=1.0, total_iters=1),
            partial(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=2, eta_min=1e-6),
        ],
        milestones=cfg.milestones,
    )

    hb = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg)
    lit = HeteroBayesLitModule(
        hb,
        optimizer=partial(torch.optim.AdamW, lr=1e-3),
        scheduler=seq_partial,
        corrupt_prob=0.4,
        wifi_corrupt_prob=0.25,
    )

    ckpt_dir = tmp_path / "ckpt_out"
    ckpt_cb = ModelCheckpoint(
        dirpath=str(ckpt_dir),
        filename="best-{epoch:03d}",
        monitor="val/mixed_sum_mae",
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
        num_sanity_val_steps=0,
        callbacks=[ckpt_cb],
    )
    trainer.fit(lit, datamodule=dm)
    best_ckpt_path = ckpt_cb.best_model_path
    last_ckpt_path = ckpt_cb.last_model_path
    assert best_ckpt_path and Path(best_ckpt_path).exists()
    assert last_ckpt_path and Path(last_ckpt_path).exists()

    # Explicitly assert PyTorch safe weights_only=True loading passes with zero extra allowlists
    best_raw = torch.load(best_ckpt_path, map_location="cpu", weights_only=True)
    last_raw = torch.load(last_ckpt_path, map_location="cpu", weights_only=True)
    assert isinstance(best_raw["lr_schedulers"][0]["_milestones"], list)
    assert isinstance(best_raw["datamodule_hyper_parameters"]["video_list"], list)
    assert isinstance(last_raw["datamodule_hyper_parameters"]["video_save_names"], list)

    # Default Lightning test(ckpt_path="best") must succeed
    test_res = trainer.test(lit, datamodule=dm, ckpt_path="best")
    assert len(test_res) == 1 and "test/sum_zone_mae" in test_res[0]

    # Resume fit from last.ckpt to epoch 2 must succeed
    trainer2 = L.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        enable_checkpointing=False,
    )
    trainer2.fit(lit, datamodule=dm, ckpt_path=last_ckpt_path)
    assert "val/mixed_sum_mae" in trainer2.callback_metrics


def test_p0_2_freeze_lag30_non_contiguous_protocol_b_boundaries() -> None:
    """freeze_lag30 must never jump across the Protocol B 866s gap (1139 -> 1976)."""
    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    guard_idx = blocks_to_indices(PROTOCOL_B_GUARD_BLOCKS)
    allowed = sorted(set(te_idx.tolist()) | set(guard_idx.tolist()))
    forbidden = set(tr_idx.tolist()) | set(va_idx.tolist())

    total_t = 2280
    # Encode timestamp t/2280 into pixel value for all 3 cameras (slot 0,1,2)
    t_vals = torch.arange(total_t, dtype=torch.float32) / float(total_t)
    full_video = t_vals.view(total_t, 1, 1, 1).expand(total_t, 9, 4, 4).clone()
    te_video = full_video[te_idx].clone()

    # Case A: Full video + guard allowed => exact physical t-30 for all 532/532 test frames
    src_a, use_full_a, rule_a = resolve_freeze_source_indices(
        len(te_idx), lag=30, frame_indices=te_idx.tolist(), full_video_len=total_t, allowed_history_indices=allowed
    )
    assert use_full_a is True
    assert rule_a == "exact_physical_t_minus_30_guard_allowed"
    assert all(int(s) not in forbidden for s in src_a.tolist())

    frozen_a = apply_unseen_blackout(
        te_video,
        mode="freeze_lag30",
        lag=30,
        camera_slots=[0],
        frame_indices=te_idx.tolist(),
        full_video=full_video,
        allowed_history_indices=allowed,
    )
    te_list = te_idx.tolist()
    for target_t in (912, 1976, 2005, 2006):
        row = te_list.index(target_t)
        assert torch.allclose(frozen_a[row, :3], torch.full((3, 4, 4), (target_t - 30) / float(total_t)), atol=1e-6)
        # Unselected cameras stay strictly at timestamp t
        assert torch.allclose(frozen_a[row, 3:], torch.full((6, 4, 4), target_t / float(total_t)), atol=1e-6)

    # Case B: Sliced video without full_video => contiguous segment clamp (never cross gap to 1110..1139)
    src_b, use_full_b, rule_b = resolve_freeze_source_indices(
        len(te_idx), lag=30, frame_indices=te_idx.tolist(), full_video_len=None
    )
    assert use_full_b is False
    assert rule_b == "contiguous_segment_clamp"

    frozen_b = apply_unseen_blackout(
        te_video,
        mode="freeze_lag30",
        lag=30,
        camera_slots=[0],
        frame_indices=te_idx.tolist(),
    )
    expected_map = {912: 912, 1976: 1976, 2005: 1976, 2006: 1976}
    for target_t, exp_src_t in expected_map.items():
        row = te_list.index(target_t)
        assert torch.allclose(frozen_b[row, :3], torch.full((3, 4, 4), exp_src_t / float(total_t)), atol=1e-6)
        assert torch.allclose(frozen_b[row, 3:], torch.full((6, 4, 4), target_t / float(total_t)), atol=1e-6)


def test_p1_1_train_corruption_rng_determinism(tmp_path: Path) -> None:
    """Default apply_train_corruption must not call torch.seed() and must be reproducible."""
    wifi = _make_synthetic_wifi(batch=4, seed=5)
    video = _make_textured_rgb(batch=4, num_cams=3)

    torch.manual_seed(42)
    init_before = torch.initial_seed()
    w1, v1 = apply_train_corruption(wifi, video, corrupt_prob=1.0, wifi_corrupt_prob=1.0)
    assert torch.initial_seed() == init_before

    torch.manual_seed(42)
    w2, v2 = apply_train_corruption(wifi, video, corrupt_prob=1.0, wifi_corrupt_prob=1.0)
    assert torch.initial_seed() == init_before
    assert float((w1 - w2).abs().max().item()) == 0.0
    assert float((v1 - v2).abs().max().item()) == 0.0

    # Zero probabilities must not touch global RNG state
    torch.manual_seed(123)
    state_before = torch.get_rng_state()
    w0, v0 = apply_train_corruption(wifi, video, corrupt_prob=0.0, wifi_corrupt_prob=0.0)
    assert torch.equal(state_before, torch.get_rng_state())
    assert torch.equal(w0, wifi) and torch.equal(v0, video)

    # Identical seeds produce identical 1-step parameter updates
    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts)
    targets = torch.rand(4, 5) * 5.0
    states = []
    for _ in range(2):
        torch.manual_seed(42)
        net = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg)
        lit = HeteroBayesLitModule(net, optimizer=lambda p: torch.optim.AdamW(p, lr=1e-3))
        opt = torch.optim.AdamW([p for p in lit.parameters() if p.requires_grad], lr=1e-3)
        loss = lit.training_step(((wifi, video), targets), 0)
        loss.backward()
        opt.step()
        states.append({k: v.detach().clone() for k, v in net.named_parameters() if v.requires_grad})
    for k in states[0]:
        assert torch.equal(states[0][k], states[1][k]), f"Non-reproducible param update: {k}"


def test_p1_2_fused_beta_nll_analytical_bound_and_gradient() -> None:
    """Confident dual-modality fused log_var (-3.8 - ln 2) must not be clamped to -4.0."""
    s_v = torch.tensor([-3.8], requires_grad=True)
    s_w = torch.tensor([-3.8], requires_grad=True)
    mu = torch.tensor([1.0])
    y = torch.tensor([2.0])
    log_var_fused = -torch.logaddexp(-s_v, -s_w)

    loss = beta_nll_loss(
        mu,
        log_var_fused,
        y,
        beta=0.5,
        log_var_min=-4.0 - math.log(2.0),
        log_var_max=6.0,
    )
    loss.backward()

    # Theoretical values: s_f = -3.8 - ln(2) = -4.493147, loss = 4.490041, dL/ds_v = dL/ds_w = -2.337380
    s_f_val = -3.8 - math.log(2.0)
    expected_loss = math.exp(0.5 * s_f_val) * 0.5 * (math.exp(-s_f_val) * 1.0 + s_f_val)
    expected_grad = 0.5 * math.exp(0.5 * s_f_val) * 0.5 * (-math.exp(-s_f_val) * 1.0 + 1.0)
    assert math.isclose(float(loss.item()), expected_loss, rel_tol=1e-5, abs_tol=1e-5)
    assert s_v.grad is not None and math.isclose(float(s_v.grad.item()), expected_grad, rel_tol=1e-4, abs_tol=1e-4)
    assert s_w.grad is not None and math.isclose(float(s_w.grad.item()), expected_grad, rel_tol=1e-4, abs_tol=1e-4)


def test_p1_3_and_p2_eval_contracts_strict_r1_and_shared_v3_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate camera/split contracts, dynamic V3 slot, --strict-r1 fail-fast, and shared V3 seed."""
    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)
    hb = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg)

    # Matching default 3V contract passes
    validate_checkpoint_eval_contract(
        model_name="HeteroBayes",
        model=hb,
        eval_video_list=[3, 5, 4, 2, 1],
        eval_fusion_video_scheme=3,
        eval_split_protocol="contiguous_guard",
        ckpt_dm_hparams={"split_protocol": "contiguous_guard", "fusion_video_scheme": 3, "video_list": [3, 5, 4, 2, 1]},
    )

    # Wrong camera order rejected
    with pytest.raises(ValueError, match="active cameras"):
        validate_checkpoint_eval_contract(
            model_name="HeteroBayes",
            model=hb,
            eval_video_list=[3, 4, 5, 2, 1],
            eval_fusion_video_scheme=3,
            eval_split_protocol="contiguous_guard",
        )

    # Wrong fusion_video_scheme rejected
    with pytest.raises(ValueError, match="fusion_video_scheme"):
        validate_checkpoint_eval_contract(
            model_name="HeteroBayes",
            model=hb,
            eval_video_list=[3, 5, 4, 2, 1],
            eval_fusion_video_scheme=1,
            eval_split_protocol="contiguous_guard",
        )

    # Wrong split_protocol rejected (via embedded guard, ckpt dm hparams, and cfg_split_protocol)
    with pytest.raises(ValueError, match="Split protocol mismatch"):
        validate_checkpoint_eval_contract(
            model_name="HeteroBayes",
            model=hb,
            eval_video_list=[3, 5, 4, 2, 1],
            eval_fusion_video_scheme=3,
            eval_split_protocol="legacy_swap",
            ckpt_dm_hparams={"split_protocol": "contiguous_guard"},
        )
    class _NoProtoStub(nn.Module):
        fusion_video_scheme = 3
        video_list = [3, 5, 4, 2, 1]
    with pytest.raises(ValueError, match="Split protocol mismatch"):
        validate_checkpoint_eval_contract(
            model_name="Stub",
            model=_NoProtoStub(),
            eval_video_list=[3, 5, 4, 2, 1],
            eval_fusion_video_scheme=3,
            eval_split_protocol="legacy_swap",
            ckpt_dm_hparams=None,
            cfg_split_protocol="contiguous_guard",
        )

    # Dynamic V3 slot lookup
    assert resolve_single_cam_v3_slot([5, 4, 3, 2, 1], 3) == 2
    with pytest.raises(ValueError, match="V3"):
        resolve_single_cam_v3_slot([5, 4, 2, 1, 3], 3)

    # P2-1: --strict-r1 fails fast when --r1-wifi-dir is omitted or missing files
    from scripts import eval_r1_degradation_grid as eval_grid_mod

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_r1_degradation_grid.py",
            "--data-dir",
            str(tmp_path),
            "--strict-r1",
            "--output-json",
            str(tmp_path / "out.json"),
        ],
    )
    with pytest.raises(ValueError, match="--strict-r1 requires --r1-wifi-dir"):
        eval_grid_mod.main()

    empty_r1 = tmp_path / "empty_r1"
    empty_r1.mkdir()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_r1_degradation_grid.py",
            "--data-dir",
            str(tmp_path),
            "--r1-wifi-dir",
            str(empty_r1),
            "--strict-r1",
            "--output-json",
            str(tmp_path / "out2.json"),
        ],
    )
    with pytest.raises(FileNotFoundError, match="missing required WiFi file"):
        eval_grid_mod.main()

    # P2-2: Shared V3 per-camera seed produces bit-exact identical V3 pixels across scopes
    video = torch.full((4, 9, 16, 16), 0.5)
    single_deg = apply_test_visual_regime(
        video,
        "unseen_lowlight_g4",
        camera_slots=[0],
        camera_ids=[3],
        seed=12345,
    )
    all_deg = apply_test_visual_regime(
        video,
        "unseen_lowlight_g4",
        camera_slots=[0, 1, 2],
        camera_ids=[3, 5, 4],
        seed=12345,
    )
    assert float((single_deg[:, :3] - all_deg[:, :3]).abs().max().item()) == 0.0
    # Unselected V5/V4 in single_cam_v3 stay untouched while degraded in all_cams
    assert torch.equal(single_deg[:, 3:], video[:, 3:])
    assert not torch.equal(all_deg[:, 3:], video[:, 3:])
