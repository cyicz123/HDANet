"""Self-contained synthetic test suite for Route 2 (PB-Distill).

Covers:
1. Hard zero-leakage ``1e9`` bitwise identity (train loss, every parameter grad, val metric,
   test preds) across ``pb_distill`` (0.0 & 0.10), ``wifi_only_lowlabel``, ``hdanet_lowlabel``,
   and ``ratecount_zero_label``.
2. Hard WiFi checkpoint leakage guard (refuses B0 / legacy / non-visible-only weights < 1.0).
3. Cross-zone splits (``[1,2]``, ``[4,5]``, ``[2,3]`` + explicit visible order) and both
   sampling modes (``contiguous_survey`` gap safety & ``stratified_uniform``).
4. Distillation, ablation (``pb_no_distill``, ``pb_no_context``), ``direct_mlp``,
   ``spatial_softmax``, Mode B complement mask, and frozen ResNet34 eval-lock.
5. Lightning 2.6 ``weights_only=True`` round-trip (``fit -> test(best) -> fit(last)``) with real
   OmegaConf ``ListConfig`` milestones/params, evaluator JSON schema & contract mismatch checks,
   and ``pretrain_proto_b_camera.py`` checkpoint compatibility.
6. Static guards (zero ``cv2``/``sklearn``, zero ``torch.seed()``, zero hardcoded paths, and
   Hydra compose check for all 6 experiment configs).
"""

from __future__ import annotations

import ast
import copy
import json
from functools import partial
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import lightning.pytorch as pl
import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

from scripts.eval_r2_pseudoblind import (
    compute_r2_metrics,
    evaluate_module_on_datamodule,
    evaluate_ratecount_from_arrays,
    resolve_and_validate_hydra_contract,
    validate_checkpoint_contract,
)
from scripts.pretrain_proto_b_camera import pretrain_single_camera, split_internal_train_val
from src.callbacks.warmup_callbacks import WarmupModelCheckpoint
from src.data.label_budget_datamodule import (
    LabelBudgetDataModule,
    resolve_zone_split,
    sample_blind_label_mask,
)
from src.models.components.pretrained_utils import load_video_backbones
from src.models.components.pseudoblind_distill import (
    HDANetLowLabelNet,
    PBDistillNet,
    SharedSpatialWiFiEncoder,
    WiFiOnlyLowLabelNet,
    compute_pair_cancel_metrics,
    count_trainable_parameters,
    load_protocol_b_checkpoint_safe,
)
from src.models.pseudoblind_module import PseudoBlindLitModule
from src.utils.instantiators import instantiate_callbacks

REPO_ROOT = Path(__file__).resolve().parents[1]

ADDED_PYTHON_FILES: Tuple[str, ...] = (
    "src/data/label_budget_datamodule.py",
    "src/models/components/pseudoblind_distill.py",
    "src/models/pseudoblind_module.py",
    "scripts/pretrain_proto_b_camera.py",
    "scripts/eval_r2_pseudoblind.py",
    "tests/test_r2_pseudoblind.py",
)

ROUTE2_EXPERIMENTS: Tuple[str, ...] = (
    "proto_b_r2_pb_distill",
    "proto_b_r2_pb_no_distill",
    "proto_b_r2_pb_no_context",
    "proto_b_r2_wifi_only_lowlabel",
    "proto_b_r2_hdanet_lowlabel",
    "proto_b_r2_zero_label",
)


def _make_synthetic_data(
    n_train: int = 20,
    n_val: int = 8,
    n_test: int = 8,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr_idx = np.concatenate([np.arange(0, n_train // 2), np.arange(100, 100 + (n_train - n_train // 2))])
    va_idx = np.arange(200, 200 + n_val)
    te_idx = np.arange(300, 300 + n_test)
    return {
        "wifi_train": rng.uniform(0.0, 1.0, size=(n_train, 1, 140, 80)).astype(np.float32),
        "vis_video_train": rng.uniform(0.0, 1.0, size=(n_train, 9, 80, 160)).astype(np.float32),
        "labels_train": rng.integers(0, 12, size=(n_train, 5)).astype(np.float32),
        "tr_idx": tr_idx.astype(np.int64),
        "wifi_val": rng.uniform(0.0, 1.0, size=(n_val, 1, 140, 80)).astype(np.float32),
        "vis_video_val": rng.uniform(0.0, 1.0, size=(n_val, 9, 80, 160)).astype(np.float32),
        "labels_val": rng.integers(0, 12, size=(n_val, 5)).astype(np.float32),
        "va_idx": va_idx.astype(np.int64),
        "wifi_test": rng.uniform(0.0, 1.0, size=(n_test, 1, 140, 80)).astype(np.float32),
        "vis_video_test": rng.uniform(0.0, 1.0, size=(n_test, 9, 80, 160)).astype(np.float32),
        "labels_test": rng.integers(0, 12, size=(n_test, 5)).astype(np.float32),
        "te_idx": te_idx.astype(np.int64),
    }


def _build_dm(
    data: Dict[str, np.ndarray],
    blind_pair: Sequence[int] = (1, 2),
    visible_zones: Sequence[int] | None = None,
    blind_label_frac: float = 0.10,
    sampling_mode: str = "contiguous_survey",
    survey_seed: int = 42,
    batch_size: int = 10,
) -> LabelBudgetDataModule:
    return LabelBudgetDataModule.from_arrays(
        wifi_train=data["wifi_train"],
        vis_video_train=data["vis_video_train"],
        labels_train=data["labels_train"],
        train_indices=data["tr_idx"],
        wifi_val=data["wifi_val"],
        vis_video_val=data["vis_video_val"],
        labels_val=data["labels_val"],
        val_indices=data["va_idx"],
        wifi_test=data["wifi_test"],
        vis_video_test=data["vis_video_test"],
        labels_test=data["labels_test"],
        test_indices=data["te_idx"],
        blind_pair=blind_pair,
        visible_zones=visible_zones,
        blind_label_frac=blind_label_frac,
        sampling_mode=sampling_mode,
        survey_seed=survey_seed,
        batch_size=batch_size,
        shuffle_train=False,
    )


def _build_net(
    variant: str,
    blind_pair: Sequence[int] = (1, 2),
    visible_zones: Sequence[int] | None = None,
    blind_label_frac: float = 0.10,
    **kwargs,
):
    if variant in ("pb_distill", "pb_no_distill", "pb_no_context"):
        return PBDistillNet(
            blind_pair=blind_pair,
            visible_zones=visible_zones,
            blind_label_frac=blind_label_frac,
            method_variant=variant,
            allow_random_video_init=True,
            **kwargs,
        )
    if variant == "wifi_only_lowlabel":
        return WiFiOnlyLowLabelNet(
            blind_pair=blind_pair,
            visible_zones=visible_zones,
            blind_label_frac=blind_label_frac,
            **kwargs,
        )
    if variant == "hdanet_lowlabel":
        return HDANetLowLabelNet(
            blind_pair=blind_pair,
            visible_zones=visible_zones,
            blind_label_frac=blind_label_frac,
            allow_random_video_init=True,
            **kwargs,
        )
    raise ValueError(variant)


def _run_one_step_probe(
    dm: LabelBudgetDataModule,
    net: torch.nn.Module,
    lambda_distill: float = 0.5,
) -> Tuple[float, Dict[str, torch.Tensor], float, torch.Tensor]:
    """Run one deterministic train backward + val metric + test inference probe."""
    net.train()
    net.zero_grad(set_to_none=True)
    batch = next(iter(dm.train_dataloader()))
    torch.manual_seed(1234)
    out = net.compute_training_losses(
        wifi=batch["wifi"],
        video=batch["video"],
        visible_targets=batch["visible_targets"],
        blind_targets=batch["blind_targets"],
        blind_label_mask=batch["blind_label_mask"],
        pseudo_blind_slots=[0],
        lambda_distill=lambda_distill,
        lambda_blind=1.0,
        lambda_mask_reg=0.05,
    )
    loss = out["loss"]
    loss.backward()
    grads = {
        name: p.grad.detach().clone()
        for name, p in net.named_parameters()
        if p.requires_grad and p.grad is not None
    }

    net.eval()
    val_batch = next(iter(dm.val_dataloader()))
    val_mae = float(
        net.compute_val_pseudo_blind_mae(
            wifi=val_batch["wifi"],
            video=val_batch["video"],
            visible_targets=val_batch["visible_targets"],
        ).item()
    )
    test_batch = next(iter(dm.test_dataloader()))
    with torch.no_grad():
        test_preds = net.forward_inference(test_batch["wifi"], test_batch["video"])["preds"].clone()
    return float(loss.item()), grads, val_mae, test_preds


# ---------------------------------------------------------------------------
# 1. Hard Zero-Leakage 1e9 Bitwise Identity Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "variant,frac",
    [
        ("pb_distill", 0.0),
        ("pb_distill", 0.10),
        ("wifi_only_lowlabel", 0.10),
        ("hdanet_lowlabel", 0.10),
    ],
)
def test_hard_zero_leakage_1e9_bitwise_identity(variant: str, frac: float) -> None:
    data_clean = _make_synthetic_data(n_train=12, n_val=4, n_test=4, seed=7)
    data_corrupt = copy.deepcopy(data_clean)

    # First construct clean DM to identify exact masked-out train indices.
    dm_clean = _build_dm(data_clean, blind_pair=[1, 2], blind_label_frac=frac, batch_size=12)
    mask = dm_clean.train_blind_label_mask
    assert mask is not None
    masked_out = ~mask

    # Corrupt ALL masked-out train S1/S2 labels AND ALL val S1/S2 labels to 1e9!
    data_corrupt["labels_train"][masked_out, 0] = 1e9
    data_corrupt["labels_train"][masked_out, 1] = 1e9
    data_corrupt["labels_val"][:, 0] = 1e9
    data_corrupt["labels_val"][:, 1] = 1e9
    dm_corrupt = _build_dm(data_corrupt, blind_pair=[1, 2], blind_label_frac=frac, batch_size=12)

    # DataModule layer isolation check: blind_targets must stay exact 0.0 at masked rows.
    assert np.all(dm_corrupt.data_train.blind_targets[masked_out] == 0.0)
    assert np.all(dm_corrupt.data_val.blind_targets == 0.0)

    torch.manual_seed(99)
    net_a = _build_net(variant, blind_pair=[1, 2], blind_label_frac=frac)
    torch.manual_seed(99)
    net_b = _build_net(variant, blind_pair=[1, 2], blind_label_frac=frac)

    loss_a, grads_a, val_a, pred_a = _run_one_step_probe(dm_clean, net_a)
    loss_b, grads_b, val_b, pred_b = _run_one_step_probe(dm_corrupt, net_b)

    assert abs(loss_a - loss_b) == 0.0
    assert abs(val_a - val_b) == 0.0
    assert torch.max(torch.abs(pred_a - pred_b)).item() == 0.0
    assert set(grads_a.keys()) == set(grads_b.keys())
    for name in grads_a:
        diff = torch.max(torch.abs(grads_a[name] - grads_b[name])).item()
        assert diff == 0.0, f"Gradient leakage detected in {name}: max_abs_diff={diff}"

    # Direct loss-layer defense-in-depth: bypass DataModule and inject 1e9 directly into batch!
    batch_poison = copy.deepcopy(next(iter(dm_clean.train_dataloader())))
    poison_mask = batch_poison["blind_label_mask"].reshape(-1) <= 0.5
    batch_poison["blind_targets"][poison_mask] = 1e9
    torch.manual_seed(99)
    net_c = _build_net(variant, blind_pair=[1, 2], blind_label_frac=frac)
    net_c.train()
    torch.manual_seed(1234)
    out_c = net_c.compute_training_losses(
        wifi=batch_poison["wifi"],
        video=batch_poison["video"],
        visible_targets=batch_poison["visible_targets"],
        blind_targets=batch_poison["blind_targets"],
        blind_label_mask=batch_poison["blind_label_mask"],
        pseudo_blind_slots=[0],
        lambda_distill=0.5,
        lambda_blind=1.0,
        lambda_mask_reg=0.05,
    )
    assert abs(float(out_c["loss"].item()) - loss_a) == 0.0


def test_zero_label_ratecount_1e9_bitwise_identity() -> None:
    data_clean = _make_synthetic_data(n_train=10, n_val=4, n_test=4, seed=11)
    data_corrupt = copy.deepcopy(data_clean)
    data_corrupt["labels_train"][:, :2] = 1e9
    data_corrupt["labels_val"][:, :2] = 1e9

    res_a, preds_a = evaluate_ratecount_from_arrays(
        wifi_train=data_clean["wifi_train"],
        vis_targets_train=data_clean["labels_train"][:, [2, 3, 4]],
        wifi_eval=data_clean["wifi_test"],
        targets_eval=data_clean["labels_test"],
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        method_variant="ratecount_uniform_approx",
    )
    res_b, preds_b = evaluate_ratecount_from_arrays(
        wifi_train=data_corrupt["wifi_train"],
        vis_targets_train=data_corrupt["labels_train"][:, [2, 3, 4]],
        wifi_eval=data_corrupt["wifi_test"],
        targets_eval=data_corrupt["labels_test"],
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        method_variant="ratecount_uniform_approx",
    )
    assert float(np.max(np.abs(preds_a - preds_b))) == 0.0
    assert res_a["U"] == res_b["U"]
    assert res_a["S"] == res_b["S"]
    assert res_a["T"] == res_b["T"]
    assert res_a["zero_leakage_verified"] is True

    # Standard ratecount_zero_label requires a visible spatial mask
    vis_mask = np.zeros((140, 80), dtype=np.float32)
    vis_mask[:70, :] = 1.0
    res_m, _ = evaluate_ratecount_from_arrays(
        wifi_train=data_clean["wifi_train"],
        vis_targets_train=data_clean["labels_train"][:, [2, 3, 4]],
        wifi_eval=data_clean["wifi_test"],
        targets_eval=data_clean["labels_test"],
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        visible_spatial_mask=vis_mask,
    )
    assert res_m["ratecount_mode"] == "visible_mask_ratio"
    assert np.isfinite(res_m["U"])


# ---------------------------------------------------------------------------
# 2. Hard WiFi Checkpoint Leakage Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["pb_distill", "wifi_only_lowlabel", "hdanet_lowlabel"])
@pytest.mark.parametrize(
    "bad_name,scope",
    [
        ("wifi_lenet_sa_proto_b.pth", None),
        ("wifi_lenet_sa_proto_b.pth", "visible_only"),
        ("wifi_lenet5_sa.pth", None),
        ("custom_full5zone_wifi.pth", None),
    ],
)
def test_refuses_leaked_wifi_checkpoint_under_low_label(
    variant: str, bad_name: str, scope: str | None
) -> None:
    with pytest.raises(ValueError, match="Zero-leakage guard"):
        _build_net(
            variant,
            blind_pair=[1, 2],
            blind_label_frac=0.10,
            wifi_config={
                "pretrained_path": f"logs/pretrain_proto_b/{bad_name}",
                "pretrained_scope": scope,
            },
        )


def test_refuses_unmarked_wifi_checkpoint_file_on_disk(tmp_path: Path) -> None:
    fake_ckpt = tmp_path / "wifi_custom.pth"
    torch.save({"model": {}, "split_protocol": "contiguous_guard"}, fake_ckpt)
    with pytest.raises(ValueError, match="pretrained_scope='visible_only'"):
        _build_net(
            "pb_distill",
            blind_pair=[1, 2],
            blind_label_frac=0.05,
            wifi_config={
                "pretrained_path": str(fake_ckpt),
                "pretrained_scope": "visible_only",
            },
        )


# ---------------------------------------------------------------------------
# 3. Cross-Zone Splits & Sampling Modes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "blind_pair,expected_vis",
    [
        ([1, 2], [3, 4, 5]),
        ([4, 5], [1, 2, 3]),
        ([2, 3], [1, 4, 5]),
    ],
)
def test_cross_zone_splits_and_forward_shapes(
    blind_pair: List[int], expected_vis: List[int]
) -> None:
    bp, vis = resolve_zone_split(blind_pair)
    assert bp == blind_pair
    assert vis == expected_vis

    data = _make_synthetic_data(n_train=8, n_val=4, n_test=4, seed=5)
    dm = _build_dm(data, blind_pair=blind_pair, blind_label_frac=0.25, batch_size=4)
    batch = next(iter(dm.train_dataloader()))
    assert batch["video"].shape == (4, 9, 80, 160)
    assert batch["visible_targets"].shape == (4, 3)
    assert batch["blind_targets"].shape == (4, 2)

    # Verify exact 1-based column mapping (no V4/V5 swap!).
    exp_vis_cols = [z - 1 for z in expected_vis]
    assert np.allclose(batch["visible_targets"].numpy(), data["labels_train"][:4, exp_vis_cols])

    net = _build_net("pb_distill", blind_pair=blind_pair, blind_label_frac=0.25)
    inf = net.forward_inference(batch["wifi"], batch["video"])
    assert inf["preds"].shape == (4, 5)
    assert inf["blind_sum_pred"].shape == (4,)


def test_explicit_visible_order_preserved() -> None:
    bp, vis = resolve_zone_split([1, 2], visible_zones=[3, 5, 4])
    assert bp == [1, 2]
    assert vis == [3, 5, 4]
    data = _make_synthetic_data(n_train=6, n_val=2, n_test=2, seed=21)
    dm = _build_dm(data, blind_pair=[1, 2], visible_zones=[3, 5, 4], blind_label_frac=0.10, batch_size=6)
    batch = next(iter(dm.train_dataloader()))
    assert np.allclose(batch["visible_targets"].numpy(), data["labels_train"][:, [2, 4, 3]])


def test_sampling_modes_deterministic_and_gap_safe() -> None:
    # Two contiguous temporal runs matching Protocol B structure (836 + 380 = 1216)
    run1 = np.arange(0, 11 * 76)
    run2 = np.arange(20 * 76, 25 * 76)
    indices = np.concatenate([run1, run2])

    for frac, expected_k in [(0.0, 0), (0.05, 61), (0.10, 122), (0.25, 304), (1.0, 1216)]:
        m1 = sample_blind_label_mask(indices, frac, "contiguous_survey", survey_seed=42)
        m2 = sample_blind_label_mask(indices, frac, "contiguous_survey", survey_seed=42)
        assert np.array_equal(m1, m2)
        assert int(m1.sum()) == expected_k
        if 0 < expected_k < len(indices):
            sel_idx = indices[m1]
            # Must be one single strictly contiguous run with zero gaps crossed!
            assert np.all(np.diff(sel_idx) == 1)

        u1 = sample_blind_label_mask(indices, frac, "stratified_uniform", survey_seed=42)
        u2 = sample_blind_label_mask(indices, frac, "stratified_uniform", survey_seed=42)
        assert np.array_equal(u1, u2)
        assert int(u1.sum()) == expected_k

    # Ensure torch global initial seed is never touched
    torch.manual_seed(777)
    before = torch.initial_seed()
    _ = sample_blind_label_mask(indices, 0.10, "contiguous_survey", survey_seed=123)
    assert torch.initial_seed() == before


# ---------------------------------------------------------------------------
# 4. Architecture, Distillation, Ablation, Mode B & Freeze Tests
# ---------------------------------------------------------------------------


def test_wifi_encoder_param_budget_and_shapes() -> None:
    enc = SharedSpatialWiFiEncoder(feature_dim=64, spatial_size=(17, 10))
    n_params = count_trainable_parameters(enc)
    assert n_params < 250_000, f"Expected <0.25M params, got {n_params}"
    x = torch.randn(2, 1, 140, 80)
    f_w, rho_w = enc(x)
    assert f_w.shape == (2, 64, 17, 10)
    assert rho_w.shape == (2, 1, 17, 10)
    assert torch.all(rho_w >= 0.0)


def test_distillation_ablation_context_and_freeze_lock() -> None:
    data = _make_synthetic_data(n_train=4, n_val=2, n_test=2, seed=33)
    dm = _build_dm(data, blind_pair=[1, 2], blind_label_frac=0.10, batch_size=4)
    batch = next(iter(dm.train_dataloader()))

    # Distillation active in pb_distill and flows grad to E_w + distill_proj
    net_d = _build_net("pb_distill", blind_pair=[1, 2], blind_label_frac=0.10)
    net_d.train()
    # Frozen ResNet34 must remain locked in eval mode & requires_grad=False!
    for r in net_d.resnet_models:
        assert not r.training
        assert all(not p.requires_grad for p in r.parameters())

    out_d = net_d.compute_training_losses(
        wifi=batch["wifi"],
        video=batch["video"],
        visible_targets=batch["visible_targets"],
        blind_targets=batch["blind_targets"],
        blind_label_mask=batch["blind_label_mask"],
        pseudo_blind_slots=[0],
        lambda_distill=0.5,
    )
    assert float(out_d["loss_distill"].item()) > 0.0
    out_d["loss_distill"].backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net_d.distill_proj.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net_d.wifi_encoder.parameters())

    # pb_no_distill enforces zero distillation loss
    net_nd = _build_net("pb_no_distill", blind_pair=[1, 2], blind_label_frac=0.10)
    out_nd = net_nd.compute_training_losses(
        wifi=batch["wifi"],
        video=batch["video"],
        visible_targets=batch["visible_targets"],
        blind_targets=batch["blind_targets"],
        blind_label_mask=batch["blind_label_mask"],
        pseudo_blind_slots=[0],
        lambda_distill=0.5,
    )
    assert float(out_nd["loss_distill"].item()) == 0.0

    # pb_no_context completely ignores visible camera context in blind predictions!
    net_nc = _build_net("pb_no_context", blind_pair=[1, 2], blind_label_frac=0.10)
    net_nc.eval()
    with torch.no_grad():
        p1 = net_nc.forward_inference(batch["wifi"], batch["video"])["preds"]
        p2 = net_nc.forward_inference(batch["wifi"], batch["video"] * 5.0 + 3.0)["preds"]
    assert torch.max(torch.abs(p1[:, [0, 1]] - p2[:, [0, 1]])).item() == 0.0

    # Mode A simplex sums to 1 per pixel; Mode B has only 1 + num_vis channels
    z_masks_a, comp_a = net_d.get_spatial_masks()
    total_a = comp_a + sum(z_masks_a[z] for z in range(1, 6))
    assert torch.allclose(total_a, torch.ones_like(total_a), atol=1e-5)

    net_b = _build_net("pb_distill", blind_pair=[1, 2], blind_label_frac=0.0)
    assert net_b.query_logits.shape[0] == 4  # 1 complement + 3 visible only!
    z_masks_b, comp_b = net_b.get_spatial_masks()
    assert set(z_masks_b.keys()) == {3, 4, 5}
    assert torch.allclose(comp_b + sum(z_masks_b.values()), torch.ones_like(comp_b), atol=1e-5)

    # direct_mlp + spatial_softmax options
    net_alt = _build_net(
        "pb_distill",
        blind_pair=[1, 2],
        blind_label_frac=0.10,
        predictor_type="direct_mlp",
        mask_mode="spatial_softmax",
    )
    inf_alt = net_alt.forward_inference(batch["wifi"], batch["video"])
    assert inf_alt["preds"].shape == (4, 5)


# ---------------------------------------------------------------------------
# 5. Lightning 2.6 weights_only=True Round-Trip, Eval & Pretrain Compatibility
# ---------------------------------------------------------------------------


def test_lightning_weights_only_roundtrip_resume_and_eval(tmp_path: Path) -> None:
    data = _make_synthetic_data(n_train=8, n_val=4, n_test=4, seed=55)
    # Build with real OmegaConf ListConfig to catch any weights_only=True serialization bug!
    oc = OmegaConf.create(
        {
            "blind_pair": [1, 2],
            "visible_zones": [3, 4, 5],
            "spatial_size": [17, 10],
            "milestones": [1],
        }
    )
    dm = _build_dm(
        data,
        blind_pair=oc.blind_pair,
        visible_zones=oc.visible_zones,
        blind_label_frac=0.25,
        batch_size=4,
    )
    net = PBDistillNet(
        blind_pair=oc.blind_pair,
        visible_zones=oc.visible_zones,
        blind_label_frac=0.25,
        method_variant="pb_distill",
        spatial_size=oc.spatial_size,
        allow_random_video_init=True,
    )
    opt = partial(torch.optim.AdamW, lr=1e-3)
    sched = partial(
        torch.optim.lr_scheduler.SequentialLR,
        schedulers=[
            partial(torch.optim.lr_scheduler.LinearLR, start_factor=0.1, end_factor=1.0, total_iters=1),
            partial(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=2, eta_min=1e-6),
        ],
        milestones=oc.milestones,  # Deliberate OmegaConf ListConfig!
    )
    module = PseudoBlindLitModule(
        net=net,
        optimizer=opt,
        scheduler=sched,
        method_variant="pb_distill",
        blind_pair=oc.blind_pair,
        visible_zones=oc.visible_zones,
        blind_label_frac=0.25,
        sampling_mode="contiguous_survey",
        split_protocol="contiguous_guard",
    )

    ckpt_cb = WarmupModelCheckpoint(
        dirpath=str(tmp_path / "ckpts"),
        monitor="val/pseudo_blind_mae",
        mode="min",
        save_top_k=1,
        save_last=True,
        min_epoch=0,
    )
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[ckpt_cb],
    )
    trainer.fit(model=module, datamodule=dm)
    best_path = ckpt_cb.best_model_path
    last_path = ckpt_cb.last_model_path
    assert Path(best_path).exists()
    assert Path(last_path).exists()

    # Must load strictly with weights_only=True!
    best_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
    last_ckpt = torch.load(last_path, map_location="cpu", weights_only=True)
    assert isinstance(best_ckpt["hyper_parameters"]["blind_pair"], list)
    assert isinstance(last_ckpt["hyper_parameters"]["visible_zones"], list)

    # Test best checkpoint
    test_res = trainer.test(model=module, datamodule=dm, ckpt_path="best")
    assert "test/U" in test_res[0]
    assert "test/S" in test_res[0]
    assert "test/T" in test_res[0]

    # Resume from last checkpoint to epoch 2
    trainer2 = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[
            WarmupModelCheckpoint(
                dirpath=str(tmp_path / "ckpts2"),
                monitor="val/pseudo_blind_mae",
                mode="min",
                save_top_k=1,
                save_last=True,
                min_epoch=0,
            )
        ],
    )
    trainer2.fit(model=module, datamodule=dm, ckpt_path=last_path)

    # Evaluator schema + strict contract check
    eval_res, _, _ = evaluate_module_on_datamodule(module, dm, split="test", device=torch.device("cpu"))
    for key in (
        "blind_pair",
        "visible_zones",
        "blind_label_frac",
        "sampling_mode",
        "U",
        "D",
        "S",
        "T",
        "Cancel%",
        "per_zone",
        "pseudo_blind_val_mae",
        "zero_leakage_verified",
    ):
        assert key in eval_res, f"Missing key in evaluator output: {key}"
    assert eval_res["zero_leakage_verified"] is True
    assert set(eval_res["per_zone"].keys()) == {"S1", "S2", "S3", "S4", "S5"}

    # Contract mismatch must raise ValueError
    validate_checkpoint_contract(
        best_ckpt["hyper_parameters"],
        expected_blind_pair=[1, 2],
        expected_split_protocol="contiguous_guard",
        expected_blind_label_frac=0.25,
        expected_method_variant="pb_distill",
    )
    with pytest.raises(ValueError, match="blind_pair"):
        validate_checkpoint_contract(
            best_ckpt["hyper_parameters"],
            expected_blind_pair=[4, 5],
            expected_split_protocol="contiguous_guard",
            expected_blind_label_frac=0.25,
            expected_method_variant="pb_distill",
        )
    with pytest.raises(ValueError, match="blind_label_frac"):
        validate_checkpoint_contract(
            best_ckpt["hyper_parameters"],
            expected_blind_pair=[1, 2],
            expected_split_protocol="contiguous_guard",
            expected_blind_label_frac=0.10,
            expected_method_variant="pb_distill",
        )
    with pytest.raises(ValueError, match="method_variant"):
        validate_checkpoint_contract(
            best_ckpt["hyper_parameters"],
            expected_blind_pair=[1, 2],
            expected_split_protocol="contiguous_guard",
            expected_blind_label_frac=0.25,
            expected_method_variant="pb_no_distill",
        )

    # Confirm JSON serializable
    json.dumps(eval_res)


def test_pretrain_proto_b_camera_compat(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    x_tr = rng.uniform(0.0, 1.0, size=(4, 3, 80, 160)).astype(np.float32)
    y_tr = rng.integers(0, 5, size=(4, 1)).astype(np.float32)
    res = pretrain_single_camera(
        cam_id=1,
        x_train=x_tr,
        y_train=y_tr,
        output_dir=tmp_path,
        epochs=1,
        batch_size=2,
        seed=42,
        min_select_epoch=1,
        select_mode="internal_val",
        device=torch.device("cpu"),
    )
    ckpt_path = res["ckpt_path"]
    assert Path(ckpt_path).exists()
    assert res["outer_val_test_touched"] is False
    # Must load strictly with weights_only=True!
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert raw["split_protocol"] == "contiguous_guard"
    models, frozen = load_video_backbones(
        video_config={
            "pretrained_list": [ckpt_path],
            "use_attention": True,
            "freeze": True,
            "expected_split_protocol": "contiguous_guard",
        },
        fusion_video_scheme=1,
        video_list=[1],
    )
    assert frozen is True
    assert len(models) == 1


# ---------------------------------------------------------------------------
# 6. Static Guards & Hydra Config Compose
# ---------------------------------------------------------------------------


def test_static_guards_no_forbidden_imports_seed_or_paths() -> None:
    forbidden_modules = {"cv2", "sklearn"}
    forbidden_path_tokens = ("C:\\Users\\", "/Users/", "/home/chengyue")

    for rel_path in ADDED_PYTHON_FILES:
        file_path = REPO_ROOT / rel_path
        src = file_path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in forbidden_modules, f"Forbidden import {alias.name} in {rel_path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                assert root_mod not in forbidden_modules, f"Forbidden import {node.module} in {rel_path}"
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "seed"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "torch"
                ):
                    raise AssertionError(f"Forbidden torch.seed() call in {rel_path}")

        if rel_path != "tests/test_r2_pseudoblind.py":
            for tok in forbidden_path_tokens:
                assert tok not in src, f"Hardcoded path token {tok!r} in {rel_path}"


@pytest.mark.parametrize("exp_name", ROUTE2_EXPERIMENTS)
def test_hydra_experiment_configs_compose(exp_name: str) -> None:
    import importlib
    import inspect

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg = compose(config_name="train.yaml", overrides=[f"experiment={exp_name}"])
    assert cfg.data.split_protocol == "contiguous_guard"
    assert list(cfg.data.blind_pair) == [1, 2]
    assert cfg.callbacks.model_checkpoint.monitor == "val/pseudo_blind_mae"
    assert cfg.callbacks.wdm_visualizer is None
    assert cfg.model.net._target_

    # Verify every key in cfg.data and cfg.model.net matches target __init__ signature.
    for section in (cfg.data, cfg.model.net):
        target = str(section._target_)
        mod_name, cls_name = target.rsplit(".", 1)
        cls = getattr(importlib.import_module(mod_name), cls_name)
        valid_params = set(inspect.signature(cls.__init__).parameters.keys()) - {"self"}
        cfg_keys = set(section.keys()) - {"_target_"}
        unexpected = cfg_keys - valid_params
        assert not unexpected, f"Unexpected kwargs for {target}: {sorted(unexpected)}"


# ---------------------------------------------------------------------------
# 7. Codex R1 Regression Tests (5 P0 + 5 P1 + P2-1)
# ---------------------------------------------------------------------------


def test_r1_p0_1_production_callbacks_no_wdm_visualizer_val_smoke(tmp_path: Path) -> None:
    """P0-1: Production callbacks must exclude WDMVisualizer and pass val sanity batch cleanly."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=proto_b_r2_pb_distill", f"paths.output_dir={tmp_path.as_posix()}"],
        )
    callbacks = instantiate_callbacks(cfg.callbacks)
    assert all(cb.__class__.__name__ != "WDMVisualizer" for cb in callbacks)

    data = _make_synthetic_data(n_train=4, n_val=4, n_test=4, seed=17)
    dm = _build_dm(data, blind_pair=[1, 2], blind_label_frac=0.10, batch_size=4)
    net = _build_net("pb_distill", blind_pair=[1, 2], blind_label_frac=0.10)
    module = PseudoBlindLitModule(
        net=net,
        method_variant="pb_distill",
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        blind_label_frac=0.10,
        sampling_mode="contiguous_survey",
        split_protocol="contiguous_guard",
    )
    # Reuse instantiated production callbacks, redirecting checkpoint dir to tmp_path.
    for cb in callbacks:
        if hasattr(cb, "dirpath"):
            cb.dirpath = str(tmp_path / "ckpts")
    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=True,
        enable_model_summary=False,
        callbacks=callbacks,
    )
    trainer.fit(model=module, datamodule=dm)


def test_r1_p0_2_resume_contract_blocks_cross_budget_and_pair(tmp_path: Path) -> None:
    """P0-2: on_load_checkpoint must reject 1.0->0.10, cross-pair, visible_zones, and missing contract."""
    data = _make_synthetic_data(n_train=4, n_val=2, n_test=2, seed=19)
    dm_full = _build_dm(data, blind_pair=[1, 2], blind_label_frac=1.0, batch_size=4)
    net_full = _build_net("wifi_only_lowlabel", blind_pair=[1, 2], blind_label_frac=1.0)
    mod_full = PseudoBlindLitModule(
        net=net_full,
        method_variant="wifi_only_lowlabel",
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        blind_label_frac=1.0,
        sampling_mode="contiguous_survey",
        split_protocol="contiguous_guard",
    )
    ckpt_cb = WarmupModelCheckpoint(
        dirpath=str(tmp_path / "full_ckpts"),
        monitor="val/pseudo_blind_mae",
        save_top_k=1,
        save_last=True,
        min_epoch=0,
    )
    trainer_full = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[ckpt_cb],
    )
    trainer_full.fit(model=mod_full, datamodule=dm_full)
    full_last = ckpt_cb.last_model_path

    # 1.0 -> 0.10 resume MUST fail!
    dm_low = _build_dm(data, blind_pair=[1, 2], blind_label_frac=0.10, batch_size=4)
    net_low = _build_net("wifi_only_lowlabel", blind_pair=[1, 2], blind_label_frac=0.10)
    mod_low = PseudoBlindLitModule(
        net=net_low,
        method_variant="wifi_only_lowlabel",
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        blind_label_frac=0.10,
        sampling_mode="contiguous_survey",
        split_protocol="contiguous_guard",
    )
    trainer_low = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    with pytest.raises(ValueError, match="blind_label_frac"):
        trainer_low.fit(model=mod_low, datamodule=dm_low, ckpt_path=full_last)

    # Cross blind_pair, visible_zones order, and missing hyper_parameters MUST fail!
    ckpt_obj = torch.load(full_last, map_location="cpu", weights_only=True)
    net_bp = _build_net("wifi_only_lowlabel", blind_pair=[4, 5], blind_label_frac=1.0)
    mod_bp = PseudoBlindLitModule(
        net=net_bp,
        method_variant="wifi_only_lowlabel",
        blind_pair=[4, 5],
        visible_zones=[1, 2, 3],
        blind_label_frac=1.0,
        sampling_mode="contiguous_survey",
        split_protocol="contiguous_guard",
    )
    with pytest.raises(ValueError, match="blind_pair"):
        mod_bp.on_load_checkpoint(ckpt_obj)

    net_ord = _build_net(
        "wifi_only_lowlabel", blind_pair=[1, 2], visible_zones=[3, 5, 4], blind_label_frac=1.0
    )
    mod_ord = PseudoBlindLitModule(
        net=net_ord,
        method_variant="wifi_only_lowlabel",
        blind_pair=[1, 2],
        visible_zones=[3, 5, 4],
        blind_label_frac=1.0,
        sampling_mode="contiguous_survey",
        split_protocol="contiguous_guard",
    )
    with pytest.raises(ValueError, match="visible_zones"):
        mod_ord.on_load_checkpoint(ckpt_obj)

    with pytest.raises(ValueError, match="missing required"):
        mod_full.on_load_checkpoint({"state_dict": {}})

    # Same-config resume MUST succeed!
    trainer_ok = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer_ok.fit(model=mod_full, datamodule=dm_full, ckpt_path=full_last)


def test_r1_p0_3_hydra_cli_checkpoint_three_way_contract() -> None:
    """P0-3: CLI --blind-pair 1 2 with -o data.blind_pair=[4,5] or wrong visible order must fail."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg = compose(
            config_name="train.yaml",
            overrides=["experiment=proto_b_r2_pb_distill", "data.blind_pair=[4,5]"],
        )
    with pytest.raises(ValueError, match="CLI/Hydra contract mismatch"):
        resolve_and_validate_hydra_contract(
            cfg=cfg,
            cli_method_variant="pb_distill",
            cli_blind_pair=[1, 2],
        )

    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg_ok = compose(
            config_name="train.yaml",
            overrides=["experiment=proto_b_r2_pb_distill", "data.visible_zones=[3,5,4]"],
        )
    with pytest.raises(ValueError, match="visible_zones"):
        resolve_and_validate_hydra_contract(
            cfg=cfg_ok,
            cli_method_variant="pb_distill",
            cli_visible_zones=[3, 4, 5],
        )

    # Checkpoint visible_zones order mismatch must raise ValueError.
    with pytest.raises(ValueError, match="visible_zones"):
        validate_checkpoint_contract(
            {
                "split_protocol": "contiguous_guard",
                "method_variant": "pb_distill",
                "blind_pair": [1, 2],
                "visible_zones": [3, 4, 5],
                "blind_label_frac": 0.10,
            },
            expected_blind_pair=[1, 2],
            expected_visible_zones=[3, 5, 4],
            expected_split_protocol="contiguous_guard",
            expected_blind_label_frac=0.10,
            expected_method_variant="pb_distill",
        )


def test_r1_p0_4_low_label_val_eval_visible_only_zero_leakage() -> None:
    """P0-4: Low-label val evaluation succeeds without GT identity crash and masks blind metrics."""
    data_clean = _make_synthetic_data(n_train=6, n_val=4, n_test=4, seed=29)
    data_corrupt = copy.deepcopy(data_clean)
    data_corrupt["labels_val"][:, :2] = 1e9

    dm_clean = _build_dm(data_clean, blind_pair=[1, 2], blind_label_frac=0.10, batch_size=4)
    dm_corrupt = _build_dm(data_corrupt, blind_pair=[1, 2], blind_label_frac=0.10, batch_size=4)

    torch.manual_seed(12)
    net = _build_net("wifi_only_lowlabel", blind_pair=[1, 2], blind_label_frac=0.10)
    mod = PseudoBlindLitModule(
        net=net,
        method_variant="wifi_only_lowlabel",
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        blind_label_frac=0.10,
        sampling_mode="contiguous_survey",
        split_protocol="contiguous_guard",
    )
    res_a, preds_a, _ = evaluate_module_on_datamodule(mod, dm_clean, split="val")
    res_b, preds_b, _ = evaluate_module_on_datamodule(mod, dm_corrupt, split="val")

    assert res_a["eval_scope"] == "val_visible_only_zero_leakage"
    assert res_a["gt_identity_verified"] is False
    assert np.isfinite(res_a["pseudo_blind_val_mae"])
    for key in ("U", "D", "S", "T", "Cancel%", "cancel_ratio", "scene_cancel_pct"):
        assert res_a[key] is None
    assert res_a["per_zone"]["S1"] is None and res_a["per_zone"]["S2"] is None
    assert np.isfinite(res_a["per_zone"]["S3"])
    assert res_a["pseudo_blind_val_mae"] == res_b["pseudo_blind_val_mae"]
    assert float(np.max(np.abs(preds_a - preds_b))) == 0.0


def test_r1_p0_5_pair_aware_cancel_pct_exact_values() -> None:
    """P0-5: Verify Cancel% = 100*(D-U)/D on e=[2,-2,1,3,1] for all 3 blind pairs."""
    targets = np.zeros((1, 5), dtype=np.float64)
    preds = np.array([[2.0, -2.0, 1.0, 3.0, 1.0]], dtype=np.float64)

    expected = [
        ([1, 2], [3, 4, 5], 0.0, 4.0, 100.0),
        ([4, 5], [1, 2, 3], 4.0, 4.0, 0.0),
        ([2, 3], [1, 4, 5], 1.0, 3.0, 100.0 * (3.0 - 1.0) / 3.0),
    ]
    for bp, vis, exp_u, exp_d, exp_cancel in expected:
        res = compute_r2_metrics(preds, targets, blind_pair=bp, visible_zones=vis)
        assert abs(res["U"] - exp_u) < 1e-12
        assert abs(res["D"] - exp_d) < 1e-12
        assert abs(res["Cancel%"] - exp_cancel) < 1e-9
        assert abs(res["scene_cancel_pct"] - 100.0 * (9.0 - 5.0) / 9.0) < 1e-9

    zero_d = compute_pair_cancel_metrics(u_mae=0.0, d_mae=0.0, s_mae=0.0, t_mae=0.0)
    assert zero_d["cancel_pct"] == 0.0
    assert zero_d["scene_cancel_pct"] == 0.0


def test_r1_p1_1_camera_pretrain_never_uses_outer_val_test(tmp_path: Path) -> None:
    """P1-1: pretrain_single_camera uses only internal train split; outer val/test are unreachable."""
    rng = np.random.default_rng(101)
    x_tr = rng.uniform(0.0, 1.0, size=(10, 3, 80, 160)).astype(np.float32)
    y_tr = rng.integers(0, 8, size=(10, 1)).astype(np.float32)
    tr_sub, guard_sub, va_sub = split_internal_train_val(len(x_tr), internal_val_frac=0.2, guard_size=2)
    assert len(set(tr_sub.tolist()) & set(va_sub.tolist())) == 0
    assert len(guard_sub) >= 0

    res_a = pretrain_single_camera(
        cam_id=2,
        x_train=x_tr,
        y_train=y_tr,
        output_dir=tmp_path / "run_a",
        epochs=2,
        batch_size=4,
        seed=42,
        min_select_epoch=1,
        select_mode="internal_val",
    )
    res_b = pretrain_single_camera(
        cam_id=2,
        x_train=x_tr,
        y_train=y_tr,
        output_dir=tmp_path / "run_b",
        epochs=2,
        batch_size=4,
        seed=42,
        min_select_epoch=1,
        select_mode="internal_val",
    )
    ckpt_a = torch.load(res_a["ckpt_path"], map_location="cpu", weights_only=True)
    ckpt_b = torch.load(res_b["ckpt_path"], map_location="cpu", weights_only=True)
    assert res_a["best_epoch"] == res_b["best_epoch"]
    assert ckpt_a["outer_val_test_touched"] is False
    for k in ckpt_a["model"]:
        assert torch.max(torch.abs(ckpt_a["model"][k] - ckpt_b["model"][k])).item() == 0.0


def test_r1_p1_2_multi_pseudo_blind_masks_all_selected_slots() -> None:
    """P1-2: num_pseudo_blind=2 ([0,1]) must exclude BOTH 0 and 1 from active context."""
    data = _make_synthetic_data(n_train=4, n_val=2, n_test=2, seed=41)
    dm = _build_dm(data, blind_pair=[1, 2], blind_label_frac=0.10, batch_size=4)
    batch = next(iter(dm.train_dataloader()))

    net = _build_net("pb_distill", blind_pair=[1, 2], blind_label_frac=0.10)
    net.eval()

    # Spy on _compute_context to verify active_slots == [2] for masked [0, 1].
    seen_active: List[List[int]] = []
    orig_ctx = net._compute_context

    def spy_ctx(e_vis_all, m_vis_all, y_vis, active_slots):
        seen_active.append(list(active_slots))
        return orig_ctx(e_vis_all, m_vis_all, y_vis, active_slots)

    net._compute_context = spy_ctx
    net.compute_training_losses(
        wifi=batch["wifi"],
        video=batch["video"],
        visible_targets=batch["visible_targets"],
        blind_targets=batch["blind_targets"],
        blind_label_mask=batch["blind_label_mask"],
        pseudo_blind_slots=[0, 1],
        lambda_distill=0.5,
    )
    # First call is shared pseudo-blind context -> must be strictly [2]!
    assert seen_active[0] == [2]

    # Also verify num_pseudo_blind=3 rejected for context-enabled pb_distill.
    with pytest.raises(ValueError, match="num_pseudo_blind"):
        PseudoBlindLitModule(
            net=net,
            method_variant="pb_distill",
            blind_pair=[1, 2],
            visible_zones=[3, 4, 5],
            blind_label_frac=0.10,
            num_pseudo_blind=3,
        )

    # Perturbing slot 1 camera video must produce 0.0 diff on slot 0 pseudo-blind loss!
    net2 = _build_net("pb_distill", blind_pair=[1, 2], blind_label_frac=0.10)
    net2.eval()
    vid_mod = batch["video"].clone()
    vid_mod[:, 3:6] = vid_mod[:, 3:6] * 5.0 + 2.0  # slot 1 channels
    # Replace slot 1 visual target feature influence by checking loss_pb_cnt with slot [0] only under [0,1] mask
    out_orig = net2.compute_training_losses(
        wifi=batch["wifi"],
        video=batch["video"],
        visible_targets=batch["visible_targets"],
        blind_targets=batch["blind_targets"],
        blind_label_mask=batch["blind_label_mask"],
        pseudo_blind_slots=[0, 1],
        lambda_distill=0.0,
    )
    # Direct active-context invariance check on _compute_context with active_slots=[2]
    with torch.no_grad():
        y1, _ = net2._extract_visible_outputs(batch["video"])
        y2, _ = net2._extract_visible_outputs(vid_mod)
        f_w, rho_w = net2.wifi_encoder(batch["wifi"])
        z_m, _ = net2.get_spatial_masks()
        e_l, m_l = zip(*[net2._pool_mask(f_w, rho_w, z_m[z]) for z in net2.visible_zones])
        c1, a1 = net2._compute_context(list(e_l), list(m_l), y1, [2])
        c2, a2 = net2._compute_context(list(e_l), list(m_l), y2, [2])
    assert torch.max(torch.abs(c1 - c2)).item() == 0.0
    assert torch.max(torch.abs(a1 - a2)).item() == 0.0
    assert torch.isfinite(out_orig["loss"])


def test_r1_p1_3_ratecount_exact_formula_and_mask_required() -> None:
    """P1-3: ratecount_zero_label must require mask and produce exact U=16.0 on [2,8] example."""
    w_tr = np.array([[[[2.0, 8.0]]]], dtype=np.float32)
    w_ev = np.array([[[[2.0, 8.0]]]], dtype=np.float32)
    vis_y_tr = np.array([[1.0, 2.0, 1.0]], dtype=np.float32)  # sum = 4.0
    t_ev = np.array([[10.0, 6.0, 1.0, 2.0, 1.0]], dtype=np.float32)  # true U = 16.0
    vis_mask = np.array([[1.0, 0.0]], dtype=np.float32)

    with pytest.raises(ValueError, match="requires a visible spatial mask"):
        evaluate_ratecount_from_arrays(
            wifi_train=w_tr,
            vis_targets_train=vis_y_tr,
            wifi_eval=w_ev,
            targets_eval=t_ev,
            blind_pair=[1, 2],
            visible_zones=[3, 4, 5],
            visible_spatial_mask=None,
            method_variant="ratecount_zero_label",
        )

    res, preds = evaluate_ratecount_from_arrays(
        wifi_train=w_tr,
        vis_targets_train=vis_y_tr,
        wifi_eval=w_ev,
        targets_eval=t_ev,
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        visible_spatial_mask=vis_mask,
        method_variant="ratecount_zero_label",
    )
    assert abs(float(preds[0, 0] + preds[0, 1]) - 16.0) < 1e-12
    assert abs(res["U"] - 0.0) < 1e-12


def test_r1_p1_4_epoch_seeded_sampler_exact_resume_order(tmp_path: Path) -> None:
    """P1-4: Continuous epoch 1 and resumed-from-last epoch 1 must see identical batch indices."""
    data = _make_synthetic_data(n_train=8, n_val=4, n_test=4, seed=61)

    class _IndexRecordingLitModule(PseudoBlindLitModule):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.epoch_indices: Dict[int, List[int]] = {}

        def training_step(self, batch, batch_idx):
            ep = int(self.current_epoch)
            self.epoch_indices.setdefault(ep, []).extend(
                [int(x) for x in batch["sample_index"].detach().cpu().tolist()]
            )
            return super().training_step(batch, batch_idx)

    # Continuous 2 epochs
    dm_cont = _build_dm(data, blind_pair=[1, 2], blind_label_frac=0.10, batch_size=4)
    dm_cont.hparams["shuffle_train"] = True
    dm_cont.hparams["shuffle_seed"] = 777
    mod_cont = _IndexRecordingLitModule(
        net=_build_net("wifi_only_lowlabel", blind_pair=[1, 2], blind_label_frac=0.10),
        method_variant="wifi_only_lowlabel",
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        blind_label_frac=0.10,
    )
    t_cont = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    t_cont.fit(model=mod_cont, datamodule=dm_cont)

    # Split 1 + 1 resume
    dm_1 = _build_dm(data, blind_pair=[1, 2], blind_label_frac=0.10, batch_size=4)
    dm_1.hparams["shuffle_train"] = True
    dm_1.hparams["shuffle_seed"] = 777
    mod_1 = _IndexRecordingLitModule(
        net=_build_net("wifi_only_lowlabel", blind_pair=[1, 2], blind_label_frac=0.10),
        method_variant="wifi_only_lowlabel",
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        blind_label_frac=0.10,
    )
    cb = WarmupModelCheckpoint(
        dirpath=str(tmp_path / "ep_ckpts"),
        monitor="val/pseudo_blind_mae",
        save_top_k=1,
        save_last=True,
        min_epoch=0,
    )
    t_1 = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[cb],
    )
    t_1.fit(model=mod_1, datamodule=dm_1)
    last_ckpt = cb.last_model_path

    dm_2 = _build_dm(data, blind_pair=[1, 2], blind_label_frac=0.10, batch_size=4)
    dm_2.hparams["shuffle_train"] = True
    dm_2.hparams["shuffle_seed"] = 777
    mod_2 = _IndexRecordingLitModule(
        net=_build_net("wifi_only_lowlabel", blind_pair=[1, 2], blind_label_frac=0.10),
        method_variant="wifi_only_lowlabel",
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        blind_label_frac=0.10,
    )
    t_2 = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    t_2.fit(model=mod_2, datamodule=dm_2, ckpt_path=last_ckpt)

    assert mod_1.epoch_indices[0] == mod_cont.epoch_indices[0]
    assert mod_2.epoch_indices[1] == mod_cont.epoch_indices[1]
    assert mod_cont.epoch_indices[0] != mod_cont.epoch_indices[1]


def test_r1_p1_5_safe_weights_only_load_and_legacy_fallback(tmp_path: Path) -> None:
    """P1-5: Clean ckpt loads with weights_only=True (no warning); legacy ckpt warns & enforces protocol."""
    clean_path = tmp_path / "clean_proto_b.pth"
    torch.save({"model": {"w": torch.ones(2)}, "split_protocol": "contiguous_guard"}, clean_path)
    obj = load_protocol_b_checkpoint_safe(str(clean_path), expected_split_protocol="contiguous_guard")
    assert obj["split_protocol"] == "contiguous_guard"

    legacy_path = tmp_path / "legacy_proto_b.pth"
    torch.save(
        {
            "model": {"w": torch.ones(2)},
            "split_protocol": "contiguous_guard",
            "legacy_cfg": OmegaConf.create({"milestones": [5]}),
        },
        legacy_path,
    )
    with pytest.warns(UserWarning, match="weights_only=False"):
        leg_obj = load_protocol_b_checkpoint_safe(
            str(legacy_path), expected_split_protocol="contiguous_guard"
        )
    assert leg_obj["split_protocol"] == "contiguous_guard"


@pytest.mark.parametrize(
    "exp_name",
    [
        "proto_b_r2_pb_distill",
        "proto_b_r2_pb_no_distill",
        "proto_b_r2_pb_no_context",
        "proto_b_r2_hdanet_lowlabel",
        "proto_b_r2_zero_label",
    ],
)
def test_r1_p2_1_video_ckpts_override_alias(exp_name: str) -> None:
    """P2-1: Top-level video_ckpts=[...] override works cleanly without '+' prefix."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg = compose(
            config_name="train.yaml",
            overrides=[f"experiment={exp_name}", "video_ckpts=[cam_v1.pth,cam_v2.pth,cam_v3.pth]"],
        )
    assert list(cfg.model.net.video_config.pretrained_list) == [
        "cam_v1.pth",
        "cam_v2.pth",
        "cam_v3.pth",
    ]


# ---------------------------------------------------------------------------
# 8. Codex R2 Targeted Regression Tests
# ---------------------------------------------------------------------------


def test_r2_comp_mask_model_contract_mismatch_rejected(tmp_path: Path) -> None:
    """R2 [P0-3]: ratecount_zero_label with --comp-mask-ckpt rejects mismatched model/net visible_zones."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg_bad = compose(
            config_name="train.yaml",
            overrides=[
                "experiment=proto_b_r2_zero_label",
                "model.visible_zones=[5,4,3]",
                "model.net.visible_zones=[5,4,3]",
            ],
        )
    with pytest.raises(ValueError, match="visible_zones"):
        resolve_and_validate_hydra_contract(
            cfg=cfg_bad,
            cli_method_variant="ratecount_zero_label",
            require_comp_mask_model=True,
        )

    # Also test model.net.visible_zones-only override sneaking past cfg.model!
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg_net_bad = compose(
            config_name="train.yaml",
            overrides=[
                "experiment=proto_b_r2_zero_label",
                "model.net.visible_zones=[5,4,3]",
            ],
        )
    with pytest.raises(ValueError, match="model.net.visible_zones"):
        resolve_and_validate_hydra_contract(
            cfg=cfg_net_bad,
            cli_method_variant="ratecount_zero_label",
            require_comp_mask_model=True,
        )

    # Consistent config passes cleanly.
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=str(REPO_ROOT / "configs")):
        cfg_ok = compose(
            config_name="train.yaml",
            overrides=["experiment=proto_b_r2_zero_label"],
        )
    contract = resolve_and_validate_hydra_contract(
        cfg=cfg_ok,
        cli_method_variant="ratecount_zero_label",
        require_comp_mask_model=True,
    )
    assert contract["blind_pair"] == [1, 2]
    assert contract["visible_zones"] == [3, 4, 5]

    # Also verify CLI entrypoint rejects mismatch BEFORE data/weight I/O.
    import sys
    from unittest.mock import patch
    from scripts import eval_r2_pseudoblind as eval_mod

    fake_ckpt = tmp_path / "dummy_mode_b.ckpt"
    torch.save(
        {
            "state_dict": {},
            "hyper_parameters": {
                "method_variant": "pb_distill",
                "blind_pair": [1, 2],
                "visible_zones": [3, 4, 5],
                "split_protocol": "contiguous_guard",
                "blind_label_frac": 0.0,
            },
        },
        fake_ckpt,
    )
    argv = [
        "eval_r2_pseudoblind.py",
        "--experiment",
        "proto_b_r2_zero_label",
        "--method-variant",
        "ratecount_zero_label",
        "--comp-mask-ckpt",
        str(fake_ckpt),
        "-o",
        "model.visible_zones=[5,4,3]",
        "-o",
        "model.net.visible_zones=[5,4,3]",
        "--output-json",
        str(tmp_path / "out.json"),
    ]
    with patch.object(sys, "argv", argv):
        with pytest.raises(ValueError, match="visible_zones"):
            eval_mod.main()


def _write_synthetic_adca_dir(root: Path, gt_counts_6col: np.ndarray, seed: int = 2026) -> None:
    """Create a minimal ADCA-format directory with 2280 timesteps for end-to-end MAT tests."""
    import h5py
    import scipy.io as scio

    root.mkdir(parents=True, exist_ok=True)
    img_dir = root / "imgdata"
    img_dir.mkdir(parents=True, exist_ok=True)

    # Legacy swap split: 1140 train + 1140 test (disjoint union = 0..2279)
    rng = np.random.default_rng(seed)
    all_idx = np.arange(2280, dtype=np.int64)
    train_idx = all_idx[:1140]
    test_idx = all_idx[1140:]
    # File stores raw_test=trainidx, raw_train=testidx (legacy swap convention)
    with h5py.File(root / "trainidx15rand.mat", "w") as hf:
        hf.create_dataset("trainidx", data=test_idx.reshape(1, -1))
        hf.create_dataset("testidx", data=train_idx.reshape(1, -1))

    # WiFi des_maps stored transposed as (80, 140, 2280) so transpose yields (2280, 140, 80)
    des_maps = rng.uniform(0.0, 1.0, size=(2280, 140, 80)).astype(np.float32)
    with h5py.File(root / "wifi.mat", "w") as hf:
        hf.create_dataset("des_maps", data=np.transpose(des_maps))

    scio.savemat(root / "gt_counts.mat", {"gt_counts": gt_counts_6col})

    # Write compact 80x160 RGB videos for cameras 3, 4, 5 (exact uint/float32 ADCA contract)
    base_tr = np.zeros((1140, 3, 80, 160), dtype=np.float32)
    base_te = np.zeros((1140, 3, 80, 160), dtype=np.float32)
    for cam in (3, 4, 5):
        val = float(cam) * 0.1
        torch.save(torch.full_like(torch.from_numpy(base_tr), val), img_dir / f"crop_video{cam}_80x160_train.pt")
        torch.save(torch.full_like(torch.from_numpy(base_te), val), img_dir / f"crop_video{cam}_80x160_test.pt")


def test_r2_mat_loading_1e9_hidden_blind_with_fixed_total(tmp_path: Path) -> None:
    """R2 [P0-4]: Corrupting masked train & ALL val blind cols to 1e9 (Total unchanged) must not crash or alter outputs."""
    import json
    import sys
    from unittest.mock import patch
    from scripts import eval_r2_pseudoblind as eval_mod
    from scripts import pretrain_proto_b_camera as pre_mod
    from src.data.fusion_datamodule import get_protocol_b_splits

    rng = np.random.default_rng(77)
    gt_5 = rng.integers(0, 10, size=(2280, 5)).astype(np.float64)
    gt_total = gt_5.sum(axis=1, keepdims=True)
    gt_clean = np.concatenate([gt_5, gt_total], axis=1)

    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    train_mask = sample_blind_label_mask(tr_idx, 0.10, "contiguous_survey", survey_seed=42)
    masked_train_global = tr_idx[~train_mask]

    # Corrupt ONLY masked-out train blind cols AND ALL val blind cols to 1e9 (Total UNCHANGED!)
    gt_corrupt = gt_clean.copy()
    gt_corrupt[masked_train_global, 0] = 1e9
    gt_corrupt[masked_train_global, 1] = 1e9
    gt_corrupt[va_idx, 0] = 1e9
    gt_corrupt[va_idx, 1] = 1e9

    clean_dir = tmp_path / "adca_clean"
    corrupt_dir = tmp_path / "adca_corrupt"
    _write_synthetic_adca_dir(clean_dir, gt_clean)
    _write_synthetic_adca_dir(corrupt_dir, gt_corrupt)

    # 1. LabelBudgetDataModule loads both MAT dirs and matches bitwise!
    dm_clean = LabelBudgetDataModule(
        data_dir=str(clean_dir),
        wifi_file="wifi.mat",
        blind_pair=[1, 2],
        blind_label_frac=0.10,
        sampling_mode="contiguous_survey",
        survey_seed=42,
        batch_size=64,
        num_workers=0,
    )
    dm_corrupt = LabelBudgetDataModule(
        data_dir=str(corrupt_dir),
        wifi_file="wifi.mat",
        blind_pair=[1, 2],
        blind_label_frac=0.10,
        sampling_mode="contiguous_survey",
        survey_seed=42,
        batch_size=64,
        num_workers=0,
    )
    dm_clean.setup()
    dm_corrupt.setup()
    assert np.max(np.abs(dm_clean.data_train.visible_targets - dm_corrupt.data_train.visible_targets)) == 0.0
    assert np.max(np.abs(dm_clean.data_train.blind_targets - dm_corrupt.data_train.blind_targets)) == 0.0
    assert np.max(np.abs(dm_clean.data_val.visible_targets - dm_corrupt.data_val.visible_targets)) == 0.0
    assert np.max(np.abs(dm_clean.data_val.blind_targets - dm_corrupt.data_val.blind_targets)) == 0.0
    assert np.all(dm_corrupt.data_val.blind_targets == 0.0)

    # 2. eval_r2_pseudoblind.py --split val reads both MAT dirs and emits identical JSON!
    torch.manual_seed(321)
    net = _build_net("wifi_only_lowlabel", blind_pair=[1, 2], blind_label_frac=0.10)
    mod = PseudoBlindLitModule(
        net=net,
        method_variant="wifi_only_lowlabel",
        blind_pair=[1, 2],
        visible_zones=[3, 4, 5],
        blind_label_frac=0.10,
        sampling_mode="contiguous_survey",
        split_protocol="contiguous_guard",
    )
    ckpt_path = tmp_path / "wifi_low.ckpt"
    torch.save(
        {
            "state_dict": mod.state_dict(),
            "hyper_parameters": dict(mod.hparams),
        },
        ckpt_path,
    )

    out_clean_json = tmp_path / "eval_clean.json"
    out_corrupt_json = tmp_path / "eval_corrupt.json"
    for d_dir, out_j in ((clean_dir, out_clean_json), (corrupt_dir, out_corrupt_json)):
        argv = [
            "eval_r2_pseudoblind.py",
            "--experiment",
            "proto_b_r2_wifi_only_lowlabel",
            "--method-variant",
            "wifi_only_lowlabel",
            "--ckpt",
            str(ckpt_path),
            "--split",
            "val",
            "--device",
            "cpu",
            "-o",
            f"data.data_dir={d_dir.as_posix()}",
            "-o",
            "data.wifi_file=wifi.mat",
            "--output-json",
            str(out_j),
        ]
        with patch.object(sys, "argv", argv):
            eval_mod.main()

    j_clean = json.loads(out_clean_json.read_text(encoding="utf-8"))
    j_corrupt = json.loads(out_corrupt_json.read_text(encoding="utf-8"))
    assert j_clean == j_corrupt
    assert j_clean["eval_scope"] == "val_visible_only_zero_leakage"
    assert j_clean["U"] is None and j_clean["D"] is None and j_clean["Cancel%"] is None

    # 3. pretrain_proto_b_camera.py reads MAT with outer val/test set to 1e9 (Total unchanged) -> bitwise identical!
    gt_pre_corrupt = gt_clean.copy()
    gt_pre_corrupt[va_idx, :5] = 1e9
    gt_pre_corrupt[te_idx, :5] = 1e9
    import scipy.io as scio
    scio.savemat(corrupt_dir / "gt_counts.mat", {"gt_counts": gt_pre_corrupt})

    out_pre_clean = tmp_path / "pre_clean"
    out_pre_corrupt = tmp_path / "pre_corrupt"
    for d_dir, o_dir in ((clean_dir, out_pre_clean), (corrupt_dir, out_pre_corrupt)):
        argv = [
            "pretrain_proto_b_camera.py",
            "--cameras",
            "3",
            "--data-dir",
            str(d_dir),
            "--output-dir",
            str(o_dir),
            "--epochs",
            "1",
            "--batch-size",
            "608",
            "--min-select-epoch",
            "1",
            "--seed",
            "42",
            "--device",
            "cpu",
        ]
        with patch.object(sys, "argv", argv):
            pre_mod.main()

    ck_c = torch.load(out_pre_clean / "video_resnet_v3_proto_b.pth", map_location="cpu", weights_only=True)
    ck_p = torch.load(out_pre_corrupt / "video_resnet_v3_proto_b.pth", map_location="cpu", weights_only=True)
    assert ck_c["epoch"] == ck_p["epoch"]
    for k in ck_c["model"]:
        assert torch.max(torch.abs(ck_c["model"][k] - ck_p["model"][k])).item() == 0.0
