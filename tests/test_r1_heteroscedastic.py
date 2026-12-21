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
        ROOT / "scripts" / "eval_r1_gain_swap.py",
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


# ---------------------------------------------------------------------------
# 9. Route 1 v2 Supplement regression tests
# ---------------------------------------------------------------------------
def test_v2_legacy_2fb90f58_bit_identical_backward_compat(tmp_path: Path) -> None:
    """Default flags preserve exact 2fb90f58 state_dict keys, param count, and bit-identical forward."""
    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)

    hb = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg)
    dg = DetGateFusionNet(wifi_cfg, video_cfg, fusion_cfg)
    hb.eval()
    dg.eval()

    # No energy-deficit buffers registered under legacy default
    hb_keys = set(hb.state_dict().keys())
    dg_keys = set(dg.state_dict().keys())
    assert not any("wifi_ref_log_energy" in k for k in hb_keys)
    assert not any("wifi_ref_log_energy" in k for k in dg_keys)
    assert tuple(hb.wifi_cue_mean.shape) == (3,)
    assert tuple(dg.wifi_cue_mean.shape) == (3,)

    # Exact trainable param count parity
    hb_params = sum(p.numel() for p in hb.parameters() if p.requires_grad)
    dg_params = sum(p.numel() for p in dg.parameters() if p.requires_grad)
    assert hb_params == dg_params == 137_488

    # Simulate strict=True loading from legacy 2fb90f58 state_dict snapshot
    hb_legacy_sd = {k: v.clone() for k, v in hb.state_dict().items()}
    dg_legacy_sd = {k: v.clone() for k, v in dg.state_dict().items()}
    hb_reload = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg).eval()
    dg_reload = DetGateFusionNet(wifi_cfg, video_cfg, fusion_cfg).eval()
    hb_reload.load_state_dict(hb_legacy_sd, strict=True)
    dg_reload.load_state_dict(dg_legacy_sd, strict=True)

    wifi = _make_synthetic_wifi(batch=5, seed=17)
    video = _make_textured_rgb(batch=5, num_cams=3)

    with torch.no_grad():
        hb_out = hb_reload.forward_dict((wifi, video))
        mu_v, raw_sv, mu_w, raw_sw = hb_reload._encode_heads((wifi, video))
        sv = torch.clamp(raw_sv, -4.0, 6.0)
        sw = torch.clamp(raw_sw, -4.0, 6.0)
        tau_v = torch.exp(-sv)
        mu_w_vis = mu_w[:, [2, 4, 3]]
        alpha_ref = torch.clamp(
            ((tau_v * mu_v * mu_w_vis).sum(dim=1, keepdim=True) + 10.0)
            / torch.clamp((tau_v * (mu_w_vis * mu_w_vis)).sum(dim=1, keepdim=True) + 10.0, min=1e-6),
            0.3,
            3.0,
        )
        mu_wc_ref = alpha_ref * mu_w
        preds_ref, lvf_ref, vw_ref = bayesian_inverse_variance_fusion(
            mu_v, sv, mu_wc_ref, sw, [2, 4, 3], 5, -4.0, 6.0
        )
        assert float((hb_out["preds"] - preds_ref).abs().max().item()) == 0.0
        assert float((hb_out["log_var_fused"] - lvf_ref).abs().max().item()) == 0.0
        assert float((hb_out["vis_weights"] - vw_ref).abs().max().item()) == 0.0
        assert float((hb_out["alpha_t"] - alpha_ref).abs().max().item()) == 0.0
        assert torch.equal(hb_out["log_var_w_eff"], hb_out["log_var_w"])

        dg_out = dg_reload.forward_dict((wifi, video))
        d_mu_v, d_glv, d_mu_w, d_glw = dg_reload._encode_heads((wifi, video))
        zone_to_slot = {2: 0, 4: 1, 3: 2}
        d_cols = []
        for z in range(5):
            if z in zone_to_slot:
                k = zone_to_slot[z]
                gz = torch.sigmoid(d_glv[:, k] - d_glw[:, z])
                d_cols.append(gz * d_mu_v[:, k] + (1.0 - gz) * d_mu_w[:, z])
            else:
                d_cols.append(d_mu_w[:, z])
        dg_preds_ref = torch.stack(d_cols, dim=1)
        assert float((dg_out["preds"] - dg_preds_ref).abs().max().item()) == 0.0
        assert torch.equal(dg_out["alpha_t"], torch.ones(5, 1))
        assert torch.equal(dg_out["mu_w_cal"], dg_out["mu_w"])


def test_v2_exact_scaled_wifi_variance_and_unclipped_nll_gradients(tmp_path: Path) -> None:
    """Verify Var(alpha*W) = alpha^2 * sigma_w^2 and unclipped Beta-NLL gradients at scaled bounds."""
    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)

    hb = HeteroBayesFusionNet(
        wifi_cfg,
        video_cfg,
        fusion_cfg,
        scale_wifi_var_by_alpha=True,
        lambda_alpha=50.0,
        alpha_min=0.85,
        alpha_max=2.5,
        log_var_min=-4.0,
        log_var_max=6.0,
    )
    hb.eval()

    # Check forward exact identity on real synthetic batch
    wifi = _make_synthetic_wifi(batch=4, seed=31)
    video = _make_textured_rgb(batch=4, num_cams=3)
    with torch.no_grad():
        out = hb.forward_dict((wifi, video))
        alpha_t = out["alpha_t"]
        s_v = out["log_var_v"]
        s_w = out["log_var_w"]
        s_w_eff_ref = s_w + 2.0 * torch.log(alpha_t)
        assert float((out["log_var_w_eff"] - s_w_eff_ref).abs().max().item()) < 1e-6
        tau_w_eff_ref = torch.exp(-s_w) / (alpha_t * alpha_t)
        tau_w_eff_actual = torch.exp(-out["log_var_w_eff"])
        assert float((tau_w_eff_actual - tau_w_eff_ref).abs().max().item()) < 1e-5
        # Check visible weights and fused log_var
        for k, z in enumerate([2, 4, 3]):
            w_ref = torch.sigmoid(s_w_eff_ref[:, z] - s_v[:, k])
            lvf_ref = -torch.logaddexp(-s_v[:, k], -s_w_eff_ref[:, z])
            assert float((out["vis_weights"][:, k] - w_ref).abs().max().item()) < 1e-6
            assert float((out["log_var_fused"][:, z] - lvf_ref).abs().max().item()) < 1e-6
        # Blind zones use scaled variance s_w_eff
        for z in [0, 1]:
            assert float((out["log_var_fused"][:, z] - s_w_eff_ref[:, z]).abs().max().item()) < 1e-6

    # Check analytical unclipped gradients in HeteroBayesLitModule._compute_loss when s_w_eff > 6.0
    lit = HeteroBayesLitModule(
        hb, optimizer=lambda params: torch.optim.Adam(params, lr=1e-3)
    )
    alpha_val = 2.0
    raw_sw = torch.full((2, 5), 5.8, requires_grad=True)  # 5.8 + 2*ln(2) = 7.186 > 6.0!
    raw_sv = torch.full((2, 3), 1.0, requires_grad=True)
    alpha_t_t = torch.full((2, 1), alpha_val)
    sw_eff = raw_sw + 2.0 * torch.log(alpha_t_t)
    mu_v_t = torch.full((2, 3), 2.0)
    mu_w_cal_t = torch.full((2, 5), 2.5)
    preds_t, lvf_t, _ = bayesian_inverse_variance_fusion(
        mu_v_t,
        raw_sv,
        mu_w_cal_t,
        sw_eff,
        [2, 4, 3],
        5,
        -4.0,
        6.0,
        log_var_w_min=-4.0 + 2.0 * math.log(0.85),
        log_var_w_max=6.0 + 2.0 * math.log(2.5),
    )
    fake_out = {
        "preds": preds_t,
        "mu_v": mu_v_t,
        "log_var_v": raw_sv,
        "mu_w": mu_w_cal_t / alpha_val,
        "mu_w_cal": mu_w_cal_t,
        "log_var_w": raw_sw,
        "log_var_w_eff": sw_eff,
        "log_var_fused": lvf_t,
    }
    targets = torch.full((2, 5), 4.0)
    _, parts = lit._compute_loss(fake_out, targets)
    assert float(parts["wifi_nll"].item()) > 0.0
    (parts["wifi_nll"] + parts["fused_nll"]).backward()
    assert raw_sw.grad is not None and torch.isfinite(raw_sw.grad).all()
    assert (raw_sw.grad.abs() > 0).all(), f"Expected unclipped nonzero grad at s_w_eff=7.186, got {raw_sw.grad}"


def test_v2_all_gain_modes_and_detgate_gain_exactness(tmp_path: Path) -> None:
    """Verify all 5 HeteroBayes and 4 DetGate gain modes against handwritten formulas."""
    from src.models.components.heteroscedastic_fusion import (
        DG_VALID_GAIN_MODES,
        HB_VALID_GAIN_MODES,
    )

    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)
    wifi = _make_synthetic_wifi(batch=5, seed=13)
    video = _make_textured_rgb(batch=5, num_cams=3)

    # Invalid gain_mode rejected immediately
    with pytest.raises(ValueError, match="Invalid HeteroBayes gain_mode"):
        HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg, gain_mode="nonexistent")
    with pytest.raises(ValueError, match="Invalid DetGate gain_mode"):
        DetGateFusionNet(wifi_cfg, video_cfg, fusion_cfg, gain_mode="precision_ridge")

    lam, a_min, a_max, eq_w, eps_a = 50.0, 0.85, 2.5, 0.25, 1.0
    # Test all 5 HB modes
    for mode in HB_VALID_GAIN_MODES:
        hb = HeteroBayesFusionNet(
            wifi_cfg, video_cfg, fusion_cfg,
            use_alpha_calib=True, gain_mode=mode,
            lambda_alpha=lam, alpha_min=a_min, alpha_max=a_max,
            equal_ridge_weight=eq_w, eps_alpha=eps_a,
        ).eval()
        with torch.no_grad():
            out = hb.forward_dict((wifi, video))
            mu_v = out["mu_v"]
            mu_w_vis = out["mu_w"][:, [2, 4, 3]]
            tau_v = torch.exp(-out["log_var_v"])
            if mode == "identity":
                expected = torch.ones((5, 1))
            elif mode == "precision_ridge":
                expected = torch.clamp(
                    ((tau_v * mu_v * mu_w_vis).sum(1, keepdim=True) + lam)
                    / ((tau_v * mu_w_vis * mu_w_vis).sum(1, keepdim=True) + lam),
                    a_min, a_max,
                )
            elif mode == "equal_weight_ridge":
                expected = torch.clamp(
                    ((eq_w * mu_v * mu_w_vis).sum(1, keepdim=True) + lam)
                    / ((eq_w * mu_w_vis * mu_w_vis).sum(1, keepdim=True) + lam),
                    a_min, a_max,
                )
            elif mode == "mean_precision_ridge":
                tbar = tau_v.mean(1, keepdim=True)
                expected = torch.clamp(
                    ((tbar * mu_v * mu_w_vis).sum(1, keepdim=True) + lam)
                    / ((tbar * mu_w_vis * mu_w_vis).sum(1, keepdim=True) + lam),
                    a_min, a_max,
                )
            elif mode == "pooled_ratio":
                expected = torch.clamp(
                    (torch.relu(mu_v).sum(1, keepdim=True) + eps_a)
                    / (torch.relu(mu_w_vis).sum(1, keepdim=True) + eps_a),
                    a_min, a_max,
                )
            else:
                raise AssertionError(mode)
            assert float((out["alpha_t"] - expected).abs().max().item()) < 1e-6, f"HB {mode} mismatch"

    # use_alpha_calib=False forces identity even if gain_mode="pooled_ratio"
    hb_off = HeteroBayesFusionNet(
        wifi_cfg, video_cfg, fusion_cfg, use_alpha_calib=False, gain_mode="pooled_ratio"
    ).eval()
    with torch.no_grad():
        assert torch.equal(hb_off.forward_dict((wifi, video))["alpha_t"], torch.ones(5, 1))

    # Test all 4 DetGate modes (still exact 137,488 trainable params!)
    for mode in DG_VALID_GAIN_MODES:
        dg = DetGateFusionNet(
            wifi_cfg, video_cfg, fusion_cfg,
            use_alpha_calib=True, gain_mode=mode,
            lambda_alpha=lam, alpha_min=a_min, alpha_max=a_max,
            equal_ridge_weight=eq_w, eps_alpha=eps_a,
        ).eval()
        assert sum(p.numel() for p in dg.parameters() if p.requires_grad) == 137_488
        with torch.no_grad():
            out = dg.forward_dict((wifi, video))
            mu_v = out["mu_v"]
            mu_w = out["mu_w"]
            mu_w_vis = mu_w[:, [2, 4, 3]]
            g_v = out["vis_weights"]
            if mode == "identity":
                expected = torch.ones((5, 1))
            elif mode == "equal_weight_ridge":
                expected = torch.clamp(
                    ((eq_w * mu_v * mu_w_vis).sum(1, keepdim=True) + lam)
                    / ((eq_w * mu_w_vis * mu_w_vis).sum(1, keepdim=True) + lam),
                    a_min, a_max,
                )
            elif mode == "pooled_ratio":
                expected = torch.clamp(
                    (torch.relu(mu_v).sum(1, keepdim=True) + eps_a)
                    / (torch.relu(mu_w_vis).sum(1, keepdim=True) + eps_a),
                    a_min, a_max,
                )
            elif mode == "gate_weight_ridge":
                expected = torch.clamp(
                    ((g_v * mu_v * mu_w_vis).sum(1, keepdim=True) + lam)
                    / ((g_v * mu_w_vis * mu_w_vis).sum(1, keepdim=True) + lam),
                    a_min, a_max,
                )
            else:
                raise AssertionError(mode)
            assert float((out["alpha_t"] - expected).abs().max().item()) < 1e-6, f"DG {mode} mismatch"
            assert float((out["mu_w_cal"] - expected * mu_w).abs().max().item()) < 1e-6
            # Blind zones equal alpha_t * mu_w
            assert float((out["preds"][:, [0, 1]] - out["mu_w_cal"][:, [0, 1]]).abs().max().item()) < 1e-6
            # Default forward returns (B, 5) tensor matching forward_dict["preds"]
            assert torch.equal(dg((wifi, video)), out["preds"])


def test_v2_split_quality_cues_energy_deficit_zero_leakage_and_wifi_corruption(tmp_path: Path) -> None:
    """Test 4 cue bool combos, train-only wifi_ref_log_energy (zero val/test leak), & synthetic WiFi ops."""
    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)
    wifi = _make_synthetic_wifi(batch=6, seed=41)
    video = _make_textured_rgb(batch=6, num_cams=3)
    targets = torch.rand(6, 5) * 5.0
    dl = DataLoader(_PairDataset(wifi, video, targets), batch_size=3)

    # All 4 (use_vis_quality_cues, use_wifi_quality_cues) combos build, fit, and forward cleanly
    for vis_q in (False, True):
        for wifi_q in (False, True):
            hb = HeteroBayesFusionNet(
                wifi_cfg, video_cfg, fusion_cfg,
                use_vis_quality_cues=vis_q, use_wifi_quality_cues=wifi_q,
            )
            hb.fit_quality_cue_stats(dl)
            out = hb.forward_dict((wifi[:2], video[:2]))
            assert out["preds"].shape == (2, 5)
            assert torch.isfinite(out["preds"]).all()

    # use_wifi_energy_deficit_cue=True with effective use_wifi_quality_cues=False raises ValueError
    with pytest.raises(ValueError, match="use_wifi_energy_deficit_cue"):
        HeteroBayesFusionNet(
            wifi_cfg, video_cfg, fusion_cfg,
            use_wifi_quality_cues=False, use_wifi_energy_deficit_cue=True,
        )

    # Train-only wifi_ref_log_energy: poisoning val/test to 1e9 has ZERO effect on buffers
    tr_dl = DataLoader(_PairDataset(wifi[:4], video[:4], targets[:4]), batch_size=2)
    va_poison_dl = DataLoader(_PairDataset(torch.full((2, 1, 140, 80), 1e9), video[4:], targets[4:]), batch_size=2)
    hb_clean = HeteroBayesFusionNet(
        wifi_cfg, video_cfg, fusion_cfg, use_wifi_energy_deficit_cue=True
    )
    hb_with_poison_val = HeteroBayesFusionNet(
        wifi_cfg, video_cfg, fusion_cfg, use_wifi_energy_deficit_cue=True
    )
    assert "wifi_ref_log_energy" in hb_clean.state_dict()
    assert tuple(hb_clean.wifi_cue_mean.shape) == (4,)
    assert sum(p.numel() for p in hb_clean.parameters() if p.requires_grad) == 137_552

    hb_clean.fit_quality_cue_stats(tr_dl)
    lit_poison = HeteroBayesLitModule(
        hb_with_poison_val, optimizer=lambda params: torch.optim.Adam(params, lr=1e-3), fit_cue_stats_on_start=True
    )
    trainer = L.Trainer(
        max_epochs=1, accelerator="cpu", devices=1, logger=False,
        enable_progress_bar=False, enable_model_summary=False,
        enable_checkpointing=False, num_sanity_val_steps=0,
    )
    trainer.fit(lit_poison, train_dataloaders=tr_dl, val_dataloaders=va_poison_dl)

    assert float((hb_clean.wifi_ref_log_energy - hb_with_poison_val.wifi_ref_log_energy).abs().item()) == 0.0
    assert float((hb_clean.wifi_cue_mean - hb_with_poison_val.wifi_cue_mean).abs().max().item()) == 0.0
    assert float((hb_clean.wifi_cue_std - hb_with_poison_val.wifi_cue_std).abs().max().item()) == 0.0
    assert bool(hb_clean.wifi_ref_log_energy_fitted.item()) is True

    # energy_deficit monotonically rises as AP energy drops
    ref_e = hb_clean.wifi_ref_log_energy
    deficits = [
        float(compute_wifi_quality_cues(wifi[:2] * s, ref_log_energy=ref_e)[:, 3].mean().item())
        for s in (1.0, 0.7, 0.4, 0.15)
    ]
    assert all(deficits[i] <= deficits[i + 1] for i in range(len(deficits) - 1)), deficits
    assert deficits[-1] > deficits[0]

    # Configurable synthetic WiFi degradation: deterministic, valid ranges, spatial mask works
    gen1 = torch.Generator().manual_seed(77)
    gen2 = torch.Generator().manual_seed(77)
    wm1 = sc.apply_seen_wifi_corruption(
        wifi[0], gen1, wifi_scale_min=0.10, wifi_scale_max=0.95, wifi_spatial_mask_prob=1.0
    )
    wm2 = sc.apply_seen_wifi_corruption(
        wifi[0], gen2, wifi_scale_min=0.10, wifi_scale_max=0.95, wifi_spatial_mask_prob=1.0
    )
    assert torch.equal(wm1, wm2)
    assert float((wm1 == 0.0).float().mean().item()) >= 0.10  # spatial sub-block masked to zero
    assert float(wm1.min().item()) >= 0.0

    with pytest.raises(ValueError, match="wifi_scale_min"):
        apply_train_corruption(wifi, video, wifi_scale_min=0.9, wifi_scale_max=0.2)
    with pytest.raises(ValueError, match="wifi_spatial_mask_prob"):
        apply_train_corruption(wifi, video, wifi_spatial_mask_prob=1.5)

    # Zero executable torch.seed() calls in sensor_corruptions.py (and other Route 1 files)
    for rel_path in (
        "src/data/sensor_corruptions.py",
        "src/models/components/heteroscedastic_fusion.py",
        "src/models/hetero_bayes_module.py",
        "scripts/eval_r1_degradation_grid.py",
        "scripts/eval_r1_gain_swap.py",
    ):
        fpath = ROOT / rel_path
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "seed"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                raise AssertionError(f"Forbidden torch.seed() call in {rel_path}:{node.lineno}")
    assert "r1_desmaps_raps" not in inspect.getsource(sc.apply_seen_wifi_corruption).lower()


def test_v2_provenance_binned_calibration_npz_and_gain_swap_e2e(tmp_path: Path) -> None:
    """Verify new provenance, binned calibration (incl. constant sigma), NPZ recompute, & 7+5 gain swap."""
    from scripts.eval_r1_degradation_grid import (
        compute_min_guard_gap_sec,
        compute_predictive_calibration_metrics,
        parse_ap_count_from_wifi_regime,
    )
    from scripts.eval_r1_gain_swap import (
        DETGATE_GAIN_SWAP_RULES,
        HB_GAIN_SWAP_RULES,
        _evaluate_hb_rules,
        format_markdown_report,
        run_gain_swap_evaluation,
    )

    # Constant sigma must not crash 5-quantile binning
    const_cal = compute_predictive_calibration_metrics(
        mu=np.zeros(20), sigma=np.ones(20), target=np.linspace(-2.0, 2.0, 20), num_bins=5
    )
    assert len(const_cal["reliability_bins"]) == 5
    assert sum(b["count"] for b in const_cal["reliability_bins"]) == 20
    assert 0.0 <= const_cal["cov_50"] <= const_cal["cov_68"] <= const_cal["cov_90"] <= 1.0
    assert np.isfinite(const_cal["gaussian_nll"])
    assert math.isclose(const_cal["mean_width_90"], 2.0 * 1.64485363, rel_tol=1e-6)

    # AP count mapping & Protocol B min guard gap: block 10 ends at 835, guard block 11 has 76 frames
    # (836..911), and test block 12 starts at 912 => min |t_test - t_other| == 77s (>= 76s).
    assert parse_ap_count_from_wifi_regime("wifi_clean_14ap") == 14
    assert parse_ap_count_from_wifi_regime("unseen_r1_rap4") == 10
    assert parse_ap_count_from_wifi_regime("unseen_r1_rap6") == 8
    assert parse_ap_count_from_wifi_regime("unseen_r1_rap10") == 4
    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    assert compute_min_guard_gap_sec(te_idx.tolist(), np.concatenate([tr_idx, va_idx]).tolist()) == 77

    # Build HB (legacy 2fb90f58 mode) + DetGate models and run grid eval with --save-calibration-npz
    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)
    hb = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg).eval()
    dg = DetGateFusionNet(wifi_cfg, video_cfg, fusion_cfg).eval()

    wifi_sub = _make_synthetic_wifi(batch=6, seed=55)
    video_sub = _make_textured_rgb(batch=6, num_cams=3)
    targets = torch.randint(0, 8, (6, 5)).float().numpy()
    gt_total = targets.sum(axis=1)
    wifi_by_regime = {
        "wifi_clean_14ap": wifi_sub,
        "unseen_r1_rap6": wifi_sub * 0.55,
        "unseen_r1_rap10": wifi_sub * 0.25,
    }
    npz_path = tmp_path / "cal_arrays.npz"
    grid_report = run_degradation_grid_evaluation(
        wifi_by_regime=wifi_by_regime,
        video_clean=video_sub,
        targets=targets,
        gt_total_raw=gt_total,
        runners=[
            make_fusion_runner("DetGate", dg, device=torch.device("cpu"), batch_size=3),
            make_fusion_runner("HeteroBayes", hb, device=torch.device("cpu"), batch_size=3),
        ],
        video_list=fusion_cfg["video_indices"],
        fusion_video_scheme=3,
        frame_indices=te_idx[:6].tolist(),
        save_calibration_npz=npz_path,
        meta={"split_protocol": "contiguous_guard", "min_guard_gap_sec": 77},
    )
    meta = grid_report["meta"]
    assert meta["gt_identity_verified"] is True
    assert meta["active_cameras"] == [3, 5, 4]
    assert meta["active_zone_indices"] == [2, 4, 3]
    assert meta["min_guard_gap_sec"] == 77
    assert len(meta["split_indices_sha256"]) == 64
    assert "code_git_head" in meta and "code_git_dirty" in meta

    # Verify visual & WiFi predictive calibration blocks
    low_cal = grid_report["calibration"]["single_cam_v3"]["HeteroBayes"]["unseen_lowlight"]
    assert "predictive_calibration" in low_cal
    assert len(low_cal["predictive_calibration"]["reliability_bins"]) == 5
    wifi_cal = grid_report["calibration"]["__wifi__"]["HeteroBayes"]
    assert "raw" in wifi_cal["pooled"] and "scaled" in wifi_cal["pooled"]
    assert wifi_cal["per_regime"]["unseen_r1_rap10"]["ap_count"] == 4

    # Independently reconstruct Spearman rho from saved NPZ on disk
    assert npz_path.exists()
    with np.load(str(npz_path)) as npz:
        sev = npz["single_cam_v3__HeteroBayes__unseen_lowlight__severity"]
        sig_v = npz["single_cam_v3__HeteroBayes__unseen_lowlight__sigma_v"]
        res_v = npz["single_cam_v3__HeteroBayes__unseen_lowlight__residual_v"]
        assert sev.shape == sig_v.shape == res_v.shape
        recomputed_rho = compute_spearman_rho(sig_v, sev)
        assert recomputed_rho == low_cal["spearman_rho"]
        assert "wifi__HeteroBayes__sigma_w_raw" in npz.files
        assert "wifi__HeteroBayes__sigma_w_scaled" in npz.files
        assert "wifi__HeteroBayes__ap_count" in npz.files

    # Gain-swap end-to-end (7 HB + 5 DetGate rules)
    gs_report = run_gain_swap_evaluation(
        hb_model=hb,
        dg_model=dg,
        wifi_by_regime=wifi_by_regime,
        video_clean=video_sub,
        targets=targets,
        gt_total_raw=gt_total,
        video_list=fusion_cfg["video_indices"],
        fusion_video_scheme=3,
        frame_indices=te_idx[:6].tolist(),
        batch_size=3,
        device=torch.device("cpu"),
        meta={"split_protocol": "contiguous_guard", "min_guard_gap_sec": 77},
    )
    expected_rules = set(HB_GAIN_SWAP_RULES) | set(DETGATE_GAIN_SWAP_RULES)
    assert set(gs_report["summary"].keys()) == expected_rules
    assert len(expected_rules) == 12
    for rule_name, s in gs_report["summary"].items():
        for k in ("S", "T", "S3", "S4", "S5", "U", "D", "cancel_pct", "V3_grid_mean", "AllCam_grid_mean", "alpha_mean"):
            assert k in s and np.isfinite(s[k]), f"Missing/non-finite {k} in {rule_name}"
        assert "grid_mean_alpha_bound_hit_rate" in s

    md_text = format_markdown_report(gs_report)
    assert "precision_ridge_scaled_var" in md_text
    assert "detgate_with_hb_precision_ridge" in md_text

    # Exact parity check: precision_ridge_raw_var matches direct model forward (<1e-6)
    with torch.no_grad():
        direct_out = hb.forward_dict((wifi_sub, video_sub))
        mu_v, raw_sv, mu_w, raw_sw = hb._encode_heads((wifi_sub, video_sub))
        heads = {
            "mu_v": mu_v,
            "log_var_v": torch.clamp(raw_sv, -4.0, 6.0),
            "mu_w": mu_w,
            "log_var_w": torch.clamp(raw_sw, -4.0, 6.0),
        }
        rule_outs, _ = _evaluate_hb_rules(
            heads,
            visible_zone_indices=[2, 4, 3],
            output_size=5,
            log_var_min=-4.0,
            log_var_max=6.0,
            lambda_alpha=hb.lambda_alpha,
            alpha_min=hb.alpha_min,
            alpha_max=hb.alpha_max,
            equal_ridge_weight=0.25,
            eps_alpha=1.0,
        )
        preds_raw_rule, alpha_raw_rule = rule_outs["precision_ridge_raw_var"]
        assert float((preds_raw_rule - direct_out["preds"]).abs().max().item()) < 1e-6
        assert float((alpha_raw_rule - direct_out["alpha_t"]).abs().max().item()) < 1e-6

    # Verify shuffled_precision_ridge executes exact cyclic shift [1, 2, 0]
    synth_heads = {
        "mu_v": torch.tensor([[1.0, 2.0, 10.0]]),
        "log_var_v": torch.tensor([[0.0, 2.0, -2.0]]),  # tau_v = [1.0, exp(-2), exp(2)]
        "mu_w": torch.tensor([[0.5, 0.5, 1.0, 2.0, 4.0]]),
        "log_var_w": torch.zeros((1, 5)),
    }
    synth_outs, _ = _evaluate_hb_rules(
        synth_heads,
        visible_zone_indices=[2, 4, 3],
        output_size=5,
        log_var_min=-4.0,
        log_var_max=6.0,
        lambda_alpha=10.0,
        alpha_min=0.3,
        alpha_max=3.0,
        equal_ridge_weight=0.25,
        eps_alpha=1.0,
    )
    tau_shuf = torch.exp(-synth_heads["log_var_v"])[:, [1, 2, 0]]
    mu_w_vis = synth_heads["mu_w"][:, [2, 4, 3]]
    expected_shuf_alpha = torch.clamp(
        ((tau_shuf * synth_heads["mu_v"] * mu_w_vis).sum(1, keepdim=True) + 10.0)
        / ((tau_shuf * mu_w_vis * mu_w_vis).sum(1, keepdim=True) + 10.0),
        0.3,
        3.0,
    )
    assert float((synth_outs["shuffled_precision_ridge"][1] - expected_shuf_alpha).abs().max().item()) < 1e-6


def test_v2_hydra_configs_compose_and_weights_only_roundtrip(tmp_path: Path) -> None:
    """Compose both new v2 configs, run 1-epoch fit -> test(best) -> fit(last), verify weights_only=True."""
    hydra = pytest.importorskip("hydra")
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import open_dict

    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    config_dir = str(ROOT / "configs")

    wifi_all = _make_synthetic_wifi(batch=4, seed=63)
    video_all = _make_textured_rgb(batch=4, num_cams=3)
    labels_all = torch.randint(0, 8, (4, 5)).float()

    class _DummyDM(L.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.save_hyperparameters(logger=False)

        def train_dataloader(self):
            return DataLoader(_PairDataset(wifi_all[:2], video_all[:2], labels_all[:2]), batch_size=2)

        def val_dataloader(self):
            return DataLoader(_PairDataset(wifi_all[2:], video_all[2:], labels_all[2:]), batch_size=2)

        def test_dataloader(self):
            return DataLoader(_PairDataset(wifi_all[2:], video_all[2:], labels_all[2:]), batch_size=2)

    for exp_name, expected_cls, expected_params in (
        ("proto_b_r1_hetero_v2", HeteroBayesLitModule, 137_552),
        ("proto_b_r1_det_gate_gain", DetGateLitModule, 137_488),
    ):
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(config_name="train.yaml", overrides=[f"experiment={exp_name}"])
        with open_dict(cfg):
            cfg.paths.root_dir = str(ROOT)
            cfg.model.net.wifi_config.pretrained_path = wifi_ckpt
            cfg.model.net.video_config.pretrained_list = video_ckpts

        assert float(cfg.model.wifi_scale_min) == pytest.approx(0.10)
        assert float(cfg.model.wifi_scale_max) == pytest.approx(0.95)
        assert float(cfg.model.wifi_spatial_mask_prob) == pytest.approx(0.25)

        lit = hydra.utils.instantiate(cfg.model)
        assert isinstance(lit, expected_cls)
        n_params = sum(p.numel() for p in lit.net.parameters() if p.requires_grad)
        assert n_params == expected_params, f"{exp_name} params={n_params} != {expected_params}"

        dm = _DummyDM()
        ckpt_dir = tmp_path / f"ckpt_{exp_name}"
        ckpt_cb = ModelCheckpoint(
            dirpath=str(ckpt_dir),
            filename="best-{epoch:03d}",
            monitor="val/mixed_sum_mae",
            mode="min",
            save_top_k=1,
            save_last=True,
        )
        trainer = L.Trainer(
            max_epochs=1, accelerator="cpu", devices=1, logger=False,
            enable_progress_bar=False, enable_model_summary=False,
            num_sanity_val_steps=0, callbacks=[ckpt_cb],
        )
        trainer.fit(lit, datamodule=dm)
        best_p = ckpt_cb.best_model_path
        last_p = ckpt_cb.last_model_path
        assert Path(best_p).exists() and Path(last_p).exists()

        # Verify weights_only=True load on BOTH best.ckpt and last.ckpt
        raw_best = torch.load(best_p, map_location="cpu", weights_only=True)
        raw_last = torch.load(last_p, map_location="cpu", weights_only=True)
        assert "state_dict" in raw_best and "state_dict" in raw_last
        assert bool(lit.net.cue_stats_fitted.item()) is True
        if exp_name == "proto_b_r1_hetero_v2":
            assert "net.wifi_ref_log_energy" in raw_best["state_dict"]
            assert bool(lit.net.wifi_ref_log_energy_fitted.item()) is True

        test_res = trainer.test(lit, datamodule=dm, ckpt_path="best")
        assert len(test_res) == 1 and "test/sum_zone_mae" in test_res[0]

        trainer2 = L.Trainer(
            max_epochs=2, accelerator="cpu", devices=1, logger=False,
            enable_progress_bar=False, enable_model_summary=False,
            num_sanity_val_steps=0, enable_checkpointing=False,
        )
        trainer2.fit(lit, datamodule=dm, ckpt_path=last_p)
        assert "val/mixed_sum_mae" in trainer2.callback_metrics


# ---------------------------------------------------------------------------
# 10. Codex R1 review regression tests (P0-1, P1-1, P1-2, P1-3, P2-1)
# ---------------------------------------------------------------------------
def test_codex_r1_p0_1_gain_swap_cancel_pct_semantics() -> None:
    """cancel_pct MUST equal scene-level 100*(1 - T/S); blind_cancel_pct holds 100*(D - U)/D."""
    from scripts.eval_r1_gain_swap import _compute_rule_metrics, format_markdown_report

    preds = np.array([[1.0, 1.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    targets = np.array([[0.0, 0.0, 2.0, 0.0, 0.0]], dtype=np.float64)
    gt_total_raw = np.array([2.0], dtype=np.float64)
    m = _compute_rule_metrics(
        preds=preds,
        targets=targets,
        gt_total_raw=gt_total_raw,
        video_list=[3, 5, 4, 2, 1],
        fusion_video_scheme=3,
        alpha_t=np.array([[1.0]]),
        alpha_min=0.85,
        alpha_max=2.5,
    )
    assert math.isclose(m["S"], 4.0, abs_tol=1e-9)
    assert math.isclose(m["T"], 0.0, abs_tol=1e-9)
    assert math.isclose(m["U"], 2.0, abs_tol=1e-9)
    assert math.isclose(m["D"], 2.0, abs_tol=1e-9)
    assert math.isclose(m["cancel_pct"], 100.0, abs_tol=1e-9)
    assert math.isclose(m["scene_cancel_pct"], 100.0, abs_tol=1e-9)
    assert math.isclose(m["blind_cancel_pct"], 0.0, abs_tol=1e-9)

    fake_report = {
        "meta": {
            "split_protocol": "contiguous_guard",
            "split": "test",
            "num_samples": 1,
            "min_guard_gap_sec": 77,
            "active_cameras": [3, 5, 4],
            "active_zone_indices": [2, 4, 3],
            "lambda_alpha": 50.0,
            "alpha_min": 0.85,
            "alpha_max": 2.5,
            "equal_ridge_weight": 0.25,
            "eps_alpha": 1.0,
            "gt_identity_verified": True,
            "code_git_head": "deadbeef00",
            "code_git_dirty": False,
            "code_git_verified": True,
            "split_indices_sha256": "a" * 64,
        },
        "summary": {
            "identity": {
                **m,
                "V3_grid_mean": 4.0,
                "AllCam_grid_mean": 4.0,
                "grid_mean_alpha_mean": 1.0,
                "grid_mean_alpha_bound_hit_rate": 0.0,
            }
        },
    }
    md = format_markdown_report(fake_report)
    assert "| Cancel% | BlindCancel% |" in md
    assert "| 100.00% | 0.00% |" in md


def test_codex_r1_p1_1_checkpoint_net_config_recovery(tmp_path: Path) -> None:
    """Test 3-tier recovery: embedded r1_net_config, sibling .hydra/config.yaml, and fallback."""
    import yaml
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import open_dict
    import hydra

    from scripts.eval_r1_degradation_grid import _load_model_spec_with_meta
    from scripts.eval_r1_gain_swap import _evaluate_hb_rules, _extract_hb_heads

    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)
    wifi_all = _make_synthetic_wifi(batch=4, seed=71)
    video_all = _make_textured_rgb(batch=4, num_cams=3)
    labels_all = torch.randint(0, 8, (4, 5)).float()

    # Sub-case A: Legacy 2fb90f58-style Iter 1C checkpoint (NO r1_net_config) + sibling .hydra/config.yaml
    run_dir = tmp_path / "legacy_iter1c_run"
    ckpt_dir = run_dir / "checkpoints"
    hydra_dir = run_dir / ".hydra"
    ckpt_dir.mkdir(parents=True)
    hydra_dir.mkdir(parents=True)

    hb_iter1c = HeteroBayesFusionNet(
        wifi_cfg, video_cfg, fusion_cfg,
        lambda_alpha=50.0, alpha_min=0.85, alpha_max=3.0, log_var_max=8.0,
    ).eval()
    hb_lit = HeteroBayesLitModule(hb_iter1c, optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3))
    legacy_ckpt_path = ckpt_dir / "epoch_093.ckpt"
    torch.save(
        {
            "state_dict": hb_lit.state_dict(),
            "datamodule_hyper_parameters": {"split_protocol": "contiguous_guard"},
        },
        legacy_ckpt_path,
    )
    (hydra_dir / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "model": {
                    "net": {
                        "_target_": "src.models.components.heteroscedastic_fusion.HeteroBayesFusionNet",
                        "lambda_alpha": 50.0,
                        "alpha_min": 0.85,
                        "alpha_max": 3.0,
                        "log_var_max": 8.0,
                        "wifi_config": {"pretrained_path": "${paths.root_dir}/unused.pth"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    _, mod_rec, _, _, _, info_rec = _load_model_spec_with_meta(
        str(legacy_ckpt_path),
        default_experiment="proto_b_r1_hetero_bayes",
        extra_overrides=[
            f"model.net.wifi_config.pretrained_path={wifi_ckpt}",
            f"model.net.video_config.pretrained_list=[{','.join(video_ckpts)}]",
        ],
        project_root=ROOT,
    )
    assert info_rec["net_config_source"] == "sibling_hydra_config"
    assert math.isclose(mod_rec.net.lambda_alpha, 50.0)
    assert math.isclose(mod_rec.net.alpha_min, 0.85)
    assert math.isclose(mod_rec.net.alpha_max, 3.0)
    assert math.isclose(mod_rec.net.log_var_max, 8.0)

    # Confirm precision_ridge_raw_var matches direct forward under recovered 50/0.85/3.0/8.0
    with torch.no_grad():
        direct_out = mod_rec.net.forward_dict((wifi_all, video_all))
        heads = _extract_hb_heads(mod_rec.net, wifi_all, video_all, device=torch.device("cpu"), batch_size=4)
        rule_outs, _ = _evaluate_hb_rules(
            heads,
            visible_zone_indices=list(mod_rec.net.visible_zone_indices),
            output_size=5,
            log_var_min=mod_rec.net.log_var_min,
            log_var_max=mod_rec.net.log_var_max,
            lambda_alpha=mod_rec.net.lambda_alpha,
            alpha_min=mod_rec.net.alpha_min,
            alpha_max=mod_rec.net.alpha_max,
            equal_ridge_weight=0.25,
            eps_alpha=1.0,
        )
        assert float((rule_outs["precision_ridge_raw_var"][0] - direct_out["preds"]).abs().max().item()) < 1e-6

    # Sub-case D: explicit CLI override wins over sibling .hydra/config.yaml
    _, mod_ov, _, _, _, info_ov = _load_model_spec_with_meta(
        str(legacy_ckpt_path),
        default_experiment="proto_b_r1_hetero_bayes",
        extra_overrides=[
            f"model.net.wifi_config.pretrained_path={wifi_ckpt}",
            f"model.net.video_config.pretrained_list=[{','.join(video_ckpts)}]",
            "model.net.lambda_alpha=25.0",
        ],
        project_root=ROOT,
    )
    assert info_ov["net_config_source"] == "sibling_hydra_config"
    assert math.isclose(mod_ov.net.lambda_alpha, 25.0)
    assert math.isclose(mod_ov.net.alpha_min, 0.85)

    # Sub-case C: orphan legacy checkpoint reports default_experiment_fallback
    orphan_ckpt = tmp_path / "orphan_dir" / "orphan.ckpt"
    orphan_ckpt.parent.mkdir()
    torch.save({"state_dict": hb_lit.state_dict()}, orphan_ckpt)
    _, _, _, _, _, info_orphan = _load_model_spec_with_meta(
        str(orphan_ckpt),
        default_experiment="proto_b_r1_hetero_bayes",
        extra_overrides=[
            f"model.net.wifi_config.pretrained_path={wifi_ckpt}",
            f"model.net.video_config.pretrained_list=[{','.join(video_ckpts)}]",
        ],
        project_root=ROOT,
    )
    assert info_orphan["net_config_source"] == "default_experiment_fallback"

    # Sub-case B: new proto_b_r1_det_gate_gain checkpoint loaded bare-path restores gain_mode!
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "configs")):
        cfg = compose(config_name="train.yaml", overrides=["experiment=proto_b_r1_det_gate_gain"])
    with open_dict(cfg):
        cfg.paths.root_dir = str(ROOT)
        cfg.model.net.wifi_config.pretrained_path = wifi_ckpt
        cfg.model.net.video_config.pretrained_list = video_ckpts
    dg_lit = hydra.utils.instantiate(cfg.model)

    class _DM(L.LightningDataModule):
        def __init__(self):
            super().__init__()
            self.save_hyperparameters(logger=False)

        def train_dataloader(self):
            return DataLoader(_PairDataset(wifi_all[:2], video_all[:2], labels_all[:2]), batch_size=2)

        def val_dataloader(self):
            return DataLoader(_PairDataset(wifi_all[2:], video_all[2:], labels_all[2:]), batch_size=2)

    dg_ckpt_dir = tmp_path / "dg_gain_ckpts"
    cb = ModelCheckpoint(dirpath=str(dg_ckpt_dir), filename="best", monitor="val/mixed_sum_mae", mode="min", save_top_k=1)
    trainer = L.Trainer(
        max_epochs=1, accelerator="cpu", devices=1, logger=False,
        enable_progress_bar=False, enable_model_summary=False,
        num_sanity_val_steps=0, callbacks=[cb],
    )
    trainer.fit(dg_lit, datamodule=_DM())
    dg_best = cb.best_model_path
    assert Path(dg_best).exists()

    # Must load safely under weights_only=True and contain plain-Python r1_net_config
    dg_raw = torch.load(dg_best, map_location="cpu", weights_only=True)
    assert dg_raw["r1_net_config"]["net_class"] == "DetGateFusionNet"
    assert dg_raw["r1_net_config"]["use_alpha_calib"] is True
    assert dg_raw["r1_net_config"]["gain_mode"] == "equal_weight_ridge"
    assert math.isclose(dg_raw["r1_net_config"]["lambda_alpha"], 50.0)

    # Bare-path load with legacy default_experiment="proto_b_r1_det_gate" must recover gain_mode!
    _, dg_reloaded, _, _, _, dg_info = _load_model_spec_with_meta(
        dg_best,
        default_experiment="proto_b_r1_det_gate",
        extra_overrides=[
            f"model.net.wifi_config.pretrained_path={wifi_ckpt}",
            f"model.net.video_config.pretrained_list=[{','.join(video_ckpts)}]",
        ],
        project_root=ROOT,
    )
    assert dg_info["net_config_source"] == "checkpoint_r1_net_config"
    assert dg_reloaded.net.use_alpha_calib is True
    assert dg_reloaded.net.gain_mode == "equal_weight_ridge"
    assert math.isclose(dg_reloaded.net.lambda_alpha, 50.0)
    assert math.isclose(dg_reloaded.net.alpha_min, 0.85)
    assert math.isclose(dg_reloaded.net.alpha_max, 2.5)


def test_codex_r1_p1_2_gain_swap_on_device_exact_parity(tmp_path: Path) -> None:
    """Heads & gain-swap rules stay on inference device so raw rule matches direct forward (<1e-6)."""
    from scripts.eval_r1_gain_swap import _evaluate_hb_rules, _extract_hb_heads

    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)

    gen = torch.Generator(device="cpu").manual_seed(92121)
    wifi = torch.rand((17, 1, 140, 80), generator=gen, dtype=torch.float32) * 10.0
    video = torch.rand((17, 9, 80, 160), generator=gen, dtype=torch.float32)

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    for dev in devices:
        hb = HeteroBayesFusionNet(
            wifi_cfg, video_cfg, fusion_cfg,
            lambda_alpha=10.0, alpha_min=0.3, alpha_max=3.0,
        ).to(dev).eval()
        with torch.no_grad():
            direct = hb.forward_dict((wifi.to(dev), video.to(dev)))
            heads = _extract_hb_heads(hb, wifi, video, device=dev, batch_size=17)
            for k, t in heads.items():
                assert t.device.type == dev.type, f"Expected {k} on {dev.type}, got {t.device.type}"
            outs, alpha_prec = _evaluate_hb_rules(
                heads,
                visible_zone_indices=list(hb.visible_zone_indices),
                output_size=5,
                log_var_min=hb.log_var_min,
                log_var_max=hb.log_var_max,
                lambda_alpha=hb.lambda_alpha,
                alpha_min=hb.alpha_min,
                alpha_max=hb.alpha_max,
                equal_ridge_weight=0.25,
                eps_alpha=1.0,
            )
            preds_raw, alpha_raw = outs["precision_ridge_raw_var"]
            assert preds_raw.device.type == dev.type
            assert alpha_prec.device.type == dev.type
            pred_diff = float((preds_raw - direct["preds"]).abs().max().item())
            alpha_diff = float((alpha_raw - direct["alpha_t"]).abs().max().item())
            assert pred_diff < 1e-6, f"device={dev}: pred_diff={pred_diff}"
            assert alpha_diff < 1e-6, f"device={dev}: alpha_diff={alpha_diff}"


def test_codex_r1_p1_3_backbone_checkpoint_sha256_b0_and_mixed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit --wifi-ckpt/--video-ckpts hashes are recorded for both B0-only and B0+fusion CLI runs."""
    import h5py
    import scipy.io as scio
    from scripts import eval_r1_degradation_grid as eval_grid_mod
    from scripts.eval_r1_degradation_grid import compute_file_sha256

    wifi_ckpt, video_ckpts = _write_fake_proto_b_ckpts(tmp_path / "ckpts")
    data_dir = tmp_path / "adca_tiny"
    img_dir = data_dir / "imgdata"
    img_dir.mkdir(parents=True)

    # Create tiny valid legacy_swap dataset (2280 indices, small subset populated)
    total_t = 2280
    testidx = np.arange(100, 104, dtype=np.int64)
    trainidx = np.asarray([i for i in range(total_t) if i not in set(testidx.tolist())], dtype=np.int64)
    with h5py.File(data_dir / "trainidx15rand.mat", "w") as f:
        # load_split_indices swaps raw_test -> trainidx, raw_train -> testidx
        f.create_dataset("trainidx", data=testidx.reshape(1, -1))
        f.create_dataset("testidx", data=trainidx.reshape(1, -1))

    wifi_arr = np.zeros((140, 80, total_t), dtype=np.float32)  # transposed by load_wifi_array
    wifi_arr[20:40, 10:30, testidx] = 0.2
    with h5py.File(data_dir / "des_maps_wifi_fz15_sigma2_bs1_sw60.mat", "w") as f:
        f.create_dataset("des_maps", data=wifi_arr)

    gt = np.zeros((total_t, 6), dtype=np.float32)
    gt[testidx, :5] = np.array(
        [[1, 0, 2, 1, 0], [0, 1, 1, 0, 2], [2, 1, 0, 1, 1], [1, 1, 1, 1, 1]],
        dtype=np.float32,
    )
    gt[:, 5] = gt[:, :5].sum(axis=1)
    scio.savemat(str(data_dir / "gt_counts.mat"), {"gt_counts": gt})

    for cam in (3, 4, 5):
        v_tr = np.full((len(trainidx), 3, 80, 160), 0.2, dtype=np.float32)
        v_te = np.full((len(testidx), 3, 80, 160), 0.4, dtype=np.float32)
        torch.save(torch.from_numpy(v_tr), img_dir / f"crop_video{cam}_80x160_train.pt")
        torch.save(torch.from_numpy(v_te), img_dir / f"crop_video{cam}_80x160_test.pt")

    # Note intentionally out-of-order video-ckpts relative to [3, 5, 4, 2, 1]
    v_args = [video_ckpts[2], video_ckpts[3], video_ckpts[4]]  # v3, v4, v5
    expected_hashes = {
        "B0_wifi": compute_file_sha256(wifi_ckpt),
        "B0_video_v3": compute_file_sha256(video_ckpts[2]),
        "B0_video_v4": compute_file_sha256(video_ckpts[3]),
        "B0_video_v5": compute_file_sha256(video_ckpts[4]),
    }

    # 1) B0-only CLI run
    out_b0 = tmp_path / "b0_only.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_r1_degradation_grid.py",
            "--data-dir", str(data_dir),
            "--split-protocol", "legacy_swap",
            "--split", "test",
            "--wifi-ckpt", wifi_ckpt,
            "--video-ckpts", *v_args,
            "--video-list", "3", "5", "4", "2", "1",
            "--fusion-video-scheme", "3",
            "--device", "cpu",
            "--output-json", str(out_b0),
        ],
    )
    eval_grid_mod.main()
    rep_b0 = json.loads(out_b0.read_text(encoding="utf-8"))
    for k, h in expected_hashes.items():
        assert rep_b0["meta"]["checkpoint_sha256"].get(k) == h, f"Missing/wrong hash for {k} in B0-only"

    # 2) Mixed B0 + fusion CLI run
    wifi_cfg, video_cfg, fusion_cfg = _make_cfgs(wifi_ckpt, video_ckpts, scheme=3)
    hb = HeteroBayesFusionNet(wifi_cfg, video_cfg, fusion_cfg)
    hb_lit = HeteroBayesLitModule(hb, optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3))
    hb_ckpt_path = tmp_path / "hb_mixed.ckpt"
    torch.save(
        {
            "state_dict": hb_lit.state_dict(),
            "r1_net_config": hb_lit.extract_r1_net_config(),
            "datamodule_hyper_parameters": {"split_protocol": "legacy_swap"},
        },
        hb_ckpt_path,
    )
    # Bypass expected_split_protocol check inside fusion_ckpt load by passing legacy override
    out_mix = tmp_path / "b0_plus_hb.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_r1_degradation_grid.py",
            "--data-dir", str(data_dir),
            "--split-protocol", "legacy_swap",
            "--split", "test",
            "--wifi-ckpt", wifi_ckpt,
            "--video-ckpts", *v_args,
            "--hetero-bayes-ckpt", str(hb_ckpt_path),
            "-o", f"model.net.wifi_config.pretrained_path={wifi_ckpt}",
            "-o", f"model.net.video_config.pretrained_list=[{','.join(video_ckpts)}]",
            "-o", "model.net.wifi_config.expected_split_protocol=null",
            "-o", "model.net.video_config.expected_split_protocol=null",
            "-o", "data.split_protocol=legacy_swap",
            "--video-list", "3", "5", "4", "2", "1",
            "--fusion-video-scheme", "3",
            "--device", "cpu",
            "--output-json", str(out_mix),
        ],
    )
    eval_grid_mod.main()
    rep_mix = json.loads(out_mix.read_text(encoding="utf-8"))
    for k, h in expected_hashes.items():
        assert rep_mix["meta"]["checkpoint_sha256"].get(k) == h, f"Missing/wrong hash for {k} in B0+fusion"
    assert rep_mix["meta"]["checkpoint_sha256"].get("HeteroBayes") == compute_file_sha256(hb_ckpt_path)
    assert rep_mix["meta"]["net_config_source"]["HeteroBayes"] == "checkpoint_r1_net_config"


def test_codex_r1_p2_1_git_provenance_no_git_dir(tmp_path: Path) -> None:
    """Outside a git worktree, code_git_dirty must be None and code_git_verified must be False."""
    from scripts.eval_r1_degradation_grid import get_git_provenance_info

    head_no_git, dirty_no_git, verified_no_git = get_git_provenance_info(tmp_path)
    assert head_no_git == "unknown"
    assert dirty_no_git is None
    assert verified_no_git is False

    head_ok, dirty_ok, verified_ok = get_git_provenance_info(ROOT)
    assert len(head_ok) == 40
    assert isinstance(dirty_ok, bool)
    assert verified_ok is True
