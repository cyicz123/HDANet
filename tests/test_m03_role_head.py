import argparse
from functools import partial
from pathlib import Path
from typing import Dict, List, Tuple

import hydra
import lightning as L
import numpy as np
import pytest
import rootutils
import scipy.io as scio
import torch
import torch.nn.functional as F
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict
from torch import nn
from torch.utils.data import DataLoader, Dataset

import scripts.eval_offline as eval_offline
from src.callbacks.warmup_callbacks import WarmupEarlyStopping, WarmupModelCheckpoint
from src.data.fusion_datamodule import FusionDataModule
from src.models.components.detection_lenet import DetectionLeNet
from src.models.components.detection_resnet import DetectionResNet34
from src.models.components.fusion_net_role_head import (
    FusionNetRoleSeparated,
    FusionNetSharedLightControl,
)
from src.models.fusion_module import CancelRatio, FusionLitModule, SumZoneMAE
from src.utils import validate_datamodule_model_contract

ROOT = rootutils.find_root(indicator=".project-root")
CONFIG_DIR = str(ROOT / "configs")
DEFAULT_VIDEO_LIST = [3, 5, 4, 2, 1]


def _write_fake_proto_b_ckpts(
    out_dir: Path,
    cameras: Tuple[int, ...] = (1, 2, 3, 4, 5),
    split_protocol: str = "contiguous_guard",
) -> Tuple[str, List[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wifi_path = out_dir / "wifi_lenet_sa_proto_b.pth"
    wifi_sd = DetectionLeNet(output_size=5, use_attention=True).state_dict()
    torch.save(
        {"model": wifi_sd, "split_protocol": split_protocol, "modality": "wifi"},
        wifi_path,
    )
    video_paths: List[str] = []
    resnet_sd = DetectionResNet34(output_size=1, use_attention=True).state_dict()
    for cam_id in cameras:
        vp = out_dir / f"video_resnet_v{cam_id}_proto_b.pth"
        torch.save(
            {
                "model": resnet_sd,
                "split_protocol": split_protocol,
                "modality": "video",
                "camera_id": cam_id,
            },
            vp,
        )
        video_paths.append(str(vp))
    return str(wifi_path), video_paths


def _make_configs(
    wifi_path: str,
    video_paths: List[str],
    scheme: int = 3,
    protocol: str = "contiguous_guard",
) -> Tuple[Dict, Dict, Dict]:
    wifi_cfg = {
        "pretrained_path": wifi_path,
        "freeze": True,
        "use_attention": True,
        "expected_split_protocol": protocol,
    }
    video_cfg = {
        "pretrained_list": video_paths,
        "freeze": True,
        "use_attention": True,
        "expected_split_protocol": protocol,
    }
    fusion_cfg = {
        "fusion_video_scheme": scheme,
        "video_indices": list(DEFAULT_VIDEO_LIST),
        "output_size": 5,
        "d_model": 256,
        "nhead": 4,
        "dropout": 0.1,
        "head_hidden": 128,
    }
    return wifi_cfg, video_cfg, fusion_cfg


def _count_trainable(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class _SyntheticFusionDataset(Dataset):
    def __init__(self, n: int, scheme: int, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.wifi = torch.randn(n, 1, 140, 80, generator=g)
        self.video = torch.randn(n, scheme * 3, 80, 160, generator=g)
        self.labels = torch.randint(0, 10, (n, 5), generator=g).float()

    def __len__(self) -> int:
        return self.wifi.shape[0]

    def __getitem__(self, idx: int):
        return (self.wifi[idx], self.video[idx]), self.labels[idx]


# ---------------------------------------------------------------------------
# 1. Parameter count alignment & multi-scheme forward shapes (1V/2V/3V/4V/5V)
# ---------------------------------------------------------------------------
def test_param_alignment_and_scheme_shapes(tmp_path: Path) -> None:
    wifi_path, video_paths = _write_fake_proto_b_ckpts(tmp_path / "ckpts")

    for scheme in (1, 2, 3, 4, 5):
        wifi_cfg, video_cfg, fusion_cfg = _make_configs(wifi_path, video_paths, scheme=scheme)
        role_net = FusionNetRoleSeparated(wifi_cfg, video_cfg, fusion_cfg)
        ctrl_net = FusionNetSharedLightControl(wifi_cfg, video_cfg, {**fusion_cfg, "shared_hidden": "auto"})

        p_role = _count_trainable(role_net)
        p_ctrl = _count_trainable(ctrl_net)
        rel_diff = abs(p_ctrl - p_role) / p_role

        assert p_role < 5_000_000, f"{scheme}V role_sep too large: {p_role}"
        assert p_ctrl < 5_000_000, f"{scheme}V shared_light too large: {p_ctrl}"
        assert rel_diff <= 0.01, (
            f"{scheme}V param mismatch: role={p_role}, ctrl={p_ctrl}, rel_diff={rel_diff:.4%}"
        )

        # Ensure 5V creates no unused blind-zone modules
        if scheme == 5:
            assert len(role_net.unseen_indices) == 0
            assert len(role_net.blind_heads) == 0
            assert role_net.blind_xattn is None
            assert ctrl_net.blind_xattn is None

        wifi_x = torch.randn(2, 1, 140, 80)
        vid_x = torch.randn(2, scheme * 3, 80, 160)
        role_net.eval()
        ctrl_net.eval()
        with torch.no_grad():
            out_r = role_net((wifi_x, vid_x))
            out_c = ctrl_net((wifi_x, vid_x))
        assert out_r.shape == (2, 5)
        assert out_c.shape == (2, 5)
        assert torch.isfinite(out_r).all()
        assert torch.isfinite(out_c).all()

        print(
            f"[M03 {scheme}V] role_sep={p_role:,} shared_light={p_ctrl:,} "
            f"shared_hidden={ctrl_net.shared_hidden} rel_diff={rel_diff:.4%}"
        )


# ---------------------------------------------------------------------------
# 2. Step-0 zero-interference contract (3V & 2V, eval & train modes)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("scheme", [3, 2])
@pytest.mark.parametrize("is_train", [False, True])
def test_step0_wifi_zero_interference(tmp_path: Path, scheme: int, is_train: bool) -> None:
    torch.manual_seed(123)
    wifi_path, video_paths = _write_fake_proto_b_ckpts(tmp_path / f"ckpts_s{scheme}")
    wifi_cfg, video_cfg, fusion_cfg = _make_configs(wifi_path, video_paths, scheme=scheme)

    role_net = FusionNetRoleSeparated(wifi_cfg, video_cfg, fusion_cfg)
    ctrl_net = FusionNetSharedLightControl(wifi_cfg, video_cfg, fusion_cfg)

    seen = role_net.seen_indices
    unseen = role_net.unseen_indices
    assert len(seen) == scheme
    assert len(unseen) == 5 - scheme

    wifi_clean = torch.randn(4, 1, 140, 80)
    wifi_noisy = torch.randn(4, 1, 140, 80) * 1e4
    vid_x = torch.randn(4, scheme * 3, 80, 160)

    role_net.train(is_train)
    ctrl_net.train(is_train)

    with torch.no_grad():
        torch.manual_seed(777)
        r_clean = role_net((wifi_clean, vid_x))
        torch.manual_seed(777)
        r_noisy = role_net((wifi_noisy, vid_x))

        torch.manual_seed(777)
        c_clean = ctrl_net((wifi_clean, vid_x))
        torch.manual_seed(777)
        c_noisy = ctrl_net((wifi_noisy, vid_x))

    assert torch.isfinite(r_clean).all() and torch.isfinite(r_noisy).all()
    assert torch.isfinite(c_clean).all() and torch.isfinite(c_noisy).all()

    # Exact zero interference on visible zones for RoleSeparated
    assert torch.equal(r_clean[:, seen], r_noisy[:, seen])
    assert float((r_clean[:, seen] - r_noisy[:, seen]).abs().max().item()) == 0.0

    # Unseen zones still respond to WiFi
    assert float((r_clean[:, unseen] - r_noisy[:, unseen]).abs().max().item()) > 0.0

    # SharedLightControl has NO protection gate, so visible zones DO change under WiFi noise
    assert float((c_clean[:, seen] - c_noisy[:, seen]).abs().max().item()) > 0.0


# ---------------------------------------------------------------------------
# 3. Frozen .eval() lock, BN stability, and gradient flow (incl. gate_scale)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("model_kind", ["role_sep", "shared_light"])
def test_frozen_eval_lock_and_gradient_flow(tmp_path: Path, model_kind: str) -> None:
    torch.manual_seed(42)
    wifi_path, video_paths = _write_fake_proto_b_ckpts(tmp_path / f"ckpts_{model_kind}")
    wifi_cfg, video_cfg, fusion_cfg = _make_configs(wifi_path, video_paths, scheme=3)

    if model_kind == "role_sep":
        net = FusionNetRoleSeparated(wifi_cfg, video_cfg, fusion_cfg)
    else:
        net = FusionNetSharedLightControl(wifi_cfg, video_cfg, fusion_cfg)

    frozen_params_before = {
        name: p.detach().clone()
        for name, p in net.named_parameters()
        if not p.requires_grad
    }
    assert len(frozen_params_before) > 0
    for name, p in net.named_parameters():
        if name.startswith("lenet.") or name.startswith("resnet_models."):
            assert p.requires_grad is False

    bn_buffers_before = {}
    for mod_name, mod in net.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            bn_buffers_before[f"{mod_name}.running_mean"] = mod.running_mean.detach().clone()
            bn_buffers_before[f"{mod_name}.running_var"] = mod.running_var.detach().clone()
            bn_buffers_before[f"{mod_name}.num_batches_tracked"] = mod.num_batches_tracked.detach().clone()
    assert len(bn_buffers_before) > 0

    net.train()
    assert net.lenet.training is False
    for resnet in net.resnet_models:
        assert resnet.training is False
    assert net.wifi_proj.training is True

    wifi_x = torch.randn(4, 1, 140, 80)
    vid_x = torch.randn(4, 9, 80, 160)
    target = torch.randn(4, 5)

    trainable_params = [(n, p) for n, p in net.named_parameters() if p.requires_grad]
    opt = torch.optim.Adam([p for _, p in trainable_params], lr=1e-2)

    # Step 0 backward + step (use smooth MSE loss to test architectural gradient
    # connectivity without L1 subgradient cancellation at lambda_total=0.2=1/5)
    opt.zero_grad()
    out0 = net((wifi_x, vid_x))
    loss0 = F.mse_loss(out0, target)
    loss0.backward()

    for name, p in net.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"Frozen param received grad: {name}"

    if model_kind == "role_sep":
        for i, gs in enumerate(net.gate_scale):
            assert gs.grad is not None, f"gate_scale[{i}] grad is None at step 0"
            assert torch.isfinite(gs.grad).all()
            assert float(gs.grad.abs().sum().item()) > 0.0, (
                f"gate_scale[{i}] grad must be non-zero at step 0"
            )
    else:
        for name, p in trainable_params:
            assert p.grad is not None, f"Trainable param grad is None at step 0: {name}"
            assert float(p.grad.abs().sum().item()) > 0.0, (
                f"Trainable param has zero grad at step 0: {name}"
            )

    opt.step()

    # After step 0 updates gate_scale away from 0, step 1 must give non-zero grads to ALL trainable params
    if model_kind == "role_sep":
        opt.zero_grad()
        out1 = net((wifi_x, vid_x))
        loss1 = F.mse_loss(out1, target)
        loss1.backward()
        for name, p in trainable_params:
            assert p.grad is not None, f"Trainable param grad is None at step 1: {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad at step 1: {name}"
            assert float(p.grad.abs().sum().item()) > 0.0, (
                f"Trainable param has zero grad at step 1: {name}"
            )

    # Confirm frozen params and BN buffers are bit-identical
    named_after = dict(net.named_parameters())
    for name, before in frozen_params_before.items():
        assert torch.equal(before, named_after[name]), f"Frozen param mutated: {name}"

    for mod_name, mod in net.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            assert torch.equal(bn_buffers_before[f"{mod_name}.running_mean"], mod.running_mean)
            assert torch.equal(bn_buffers_before[f"{mod_name}.running_var"], mod.running_var)
            assert torch.equal(
                bn_buffers_before[f"{mod_name}.num_batches_tracked"], mod.num_batches_tracked
            )


# ---------------------------------------------------------------------------
# 4. zone_l1_total loss, sum_zone_mae / cancel_ratio, and MSE backward compat
# ---------------------------------------------------------------------------
def test_zone_l1_total_loss_and_exact_epoch_metrics() -> None:
    class _IdentityNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fusion_video_scheme = 3
            self.video_list = list(DEFAULT_VIDEO_LIST)
            self.output_size = 5
            self.bias = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return x[0] + self.bias

    with pytest.raises(ValueError, match="Invalid loss_type"):
        FusionLitModule(
            net=_IdentityNet(), optimizer=None, scheduler=None, compile=False, loss_type="bogus"
        )

    rng = np.random.default_rng(7)
    preds_all = rng.uniform(0.0, 20.0, size=(13, 5)).astype(np.float32)
    targets_all = rng.uniform(1.0, 20.0, size=(13, 5)).astype(np.float32)

    # Uneven batch sizes [5, 8] to expose naive batch-mean bugs
    batches = [
        ((torch.from_numpy(preds_all[:5]), None), torch.from_numpy(targets_all[:5])),
        ((torch.from_numpy(preds_all[5:]), None), torch.from_numpy(targets_all[5:])),
    ]

    # Hand-computed reference
    lam = 0.35
    abs_err = np.abs(preds_all - targets_all)
    zone_maes = abs_err.mean(axis=0)
    exp_sum_zone_mae = float(zone_maes.sum())
    exp_total_mae = float(np.abs(preds_all.sum(axis=1) - targets_all.sum(axis=1)).mean())
    exp_cancel_ratio = (exp_sum_zone_mae - exp_total_mae) / max(exp_sum_zone_mae, 1e-8)
    exp_zone_l1_total = float(abs_err.mean() + lam * exp_total_mae)

    lit = FusionLitModule(
        net=_IdentityNet(),
        optimizer=None,
        scheduler=None,
        compile=False,
        loss_type="zone_l1_total",
        lambda_total=lam,
    )
    lit.on_train_start()
    lit.on_test_start()
    for i, b in enumerate(batches):
        loss_val, _, _ = lit.model_step(b)
        b_p, b_t = b[0][0], b[1]
        exp_b = float(
            np.abs(b_p.numpy() - b_t.numpy()).mean()
            + lam * np.abs(b_p.numpy().sum(axis=1) - b_t.numpy().sum(axis=1)).mean()
        )
        assert loss_val.item() == pytest.approx(exp_b, abs=1e-5)
        lit.validation_step(b, i)
        lit.test_step(b, i)

    assert lit.val_loss.compute().item() == pytest.approx(exp_zone_l1_total, abs=1e-5)
    assert lit.test_loss.compute().item() == pytest.approx(exp_zone_l1_total, abs=1e-5)
    assert lit.val_metrics["sum_zone_mae"].compute().item() == pytest.approx(exp_sum_zone_mae, abs=1e-5)
    assert lit.test_metrics["sum_zone_mae"].compute().item() == pytest.approx(exp_sum_zone_mae, abs=1e-5)
    assert lit.val_metrics["cancel_ratio"].compute().item() == pytest.approx(exp_cancel_ratio, abs=1e-5)
    assert lit.test_metrics["cancel_ratio"].compute().item() == pytest.approx(exp_cancel_ratio, abs=1e-5)

    # Zero-error edge case for SumZoneMAE and CancelRatio
    szm = SumZoneMAE(num_cameras=5)
    cr = CancelRatio(num_cameras=5)
    exact = torch.ones(4, 5)
    szm.update(exact, exact)
    cr.update(exact, exact)
    assert szm.compute().item() == 0.0
    assert cr.compute().item() == 0.0

    # Default MSE backward compatibility
    lit_mse = FusionLitModule(net=_IdentityNet(), optimizer=None, scheduler=None, compile=False)
    assert lit_mse.loss_type == "mse"
    lit_mse.on_test_start()
    for i, b in enumerate(batches):
        lit_mse.test_step(b, i)
    exp_mse = float(np.mean((preds_all - targets_all) ** 2))
    assert lit_mse.test_loss.compute().item() == pytest.approx(exp_mse, abs=1e-5)
    assert lit_mse.test_metrics["sum_zone_mae"].compute().item() == pytest.approx(exp_sum_zone_mae, abs=1e-5)
    assert lit_mse.test_metrics["cancel_ratio"].compute().item() == pytest.approx(exp_cancel_ratio, abs=1e-5)


# ---------------------------------------------------------------------------
# 5. Protocol B anti-leakage guard, Hydra configs, and 1-epoch Lightning smoke
# ---------------------------------------------------------------------------
def test_protocol_b_guards_and_hydra_instantiation(tmp_path: Path) -> None:
    fake_wifi, fake_videos = _write_fake_proto_b_ckpts(tmp_path / "proto_b")
    bad_wifi, bad_videos = _write_fake_proto_b_ckpts(tmp_path / "proto_a", split_protocol="legacy_swap")

    # Mismatched split_protocol must be refused at load time
    with pytest.raises(RuntimeError, match="Split protocol mismatch"):
        FusionNetRoleSeparated(*_make_configs(bad_wifi, fake_videos, scheme=3, protocol="contiguous_guard"))
    with pytest.raises(RuntimeError, match="Split protocol mismatch"):
        FusionNetSharedLightControl(*_make_configs(fake_wifi, bad_videos, scheme=3, protocol="contiguous_guard"))

    # validate_datamodule_model_contract rejects Protocol A metadata under Protocol B datamodule
    dm_b = FusionDataModule(
        data_dir=str(tmp_path),
        fusion_video_scheme=3,
        video_list=DEFAULT_VIDEO_LIST,
        split_protocol="contiguous_guard",
    )
    a_lit = FusionLitModule(
        net=FusionNetRoleSeparated(*_make_configs(bad_wifi, bad_videos, scheme=3, protocol="legacy_swap")),
        optimizer=None,
        scheduler=None,
        compile=False,
    )
    with pytest.raises(ValueError, match="Protocol B leakage guard"):
        validate_datamodule_model_contract(dm_b, a_lit)

    # Compose and instantiate both experiments under 3V default, 2V override, and lambda_total override
    for exp_name in ("proto_b_m03_role_sep", "proto_b_m03_shared_light"):
        for extra_overrides, exp_scheme, exp_lam in [
            ([], 3, 0.2),
            (
                [
                    "data.fusion_video_scheme=2",
                    "model.net.fusion_config.fusion_video_scheme=2",
                    "model.lambda_total=0.5",
                ],
                2,
                0.5,
            ),
        ]:
            GlobalHydra.instance().clear()
            with initialize_config_dir(version_base="1.3", config_dir=CONFIG_DIR):
                cfg = compose(
                    config_name="train.yaml",
                    return_hydra_config=True,
                    overrides=[f"experiment={exp_name}", *extra_overrides],
                )
            with open_dict(cfg):
                cfg.paths.root_dir = str(ROOT)
                cfg.paths.output_dir = str(tmp_path / exp_name)
                cfg.paths.log_dir = str(tmp_path / exp_name)
            HydraConfig().set_config(cfg)

            assert "logs/pretrain_proto_b/wifi_lenet_sa_proto_b.pth" in str(
                cfg.model.net.wifi_config.pretrained_path
            )
            assert cfg.model.net.wifi_config.expected_split_protocol == "contiguous_guard"
            assert cfg.model.net.video_config.expected_split_protocol == "contiguous_guard"
            for vp in cfg.model.net.video_config.pretrained_list:
                assert "logs/pretrain_proto_b/video_resnet_v" in str(vp)
            assert cfg.model.loss_type == "zone_l1_total"
            assert cfg.model.lambda_total == pytest.approx(exp_lam)
            assert cfg.data.split_protocol == "contiguous_guard"

            mc = hydra.utils.instantiate(cfg.callbacks.model_checkpoint)
            es = hydra.utils.instantiate(cfg.callbacks.early_stopping)
            assert isinstance(mc, WarmupModelCheckpoint)
            assert mc.min_epoch == 20 and mc.monitor == "val/loss"
            assert isinstance(es, WarmupEarlyStopping)
            assert es.min_epoch == 20 and es.monitor == "val/loss" and es.patience == 100

            # Point to synthetic valid Protocol B ckpts for instantiation
            with open_dict(cfg):
                cfg.model.net.wifi_config.pretrained_path = fake_wifi
                cfg.model.net.video_config.pretrained_list = fake_videos

            dm = hydra.utils.instantiate(cfg.data)
            lit = hydra.utils.instantiate(cfg.model)
            validate_datamodule_model_contract(dm, lit)
            assert lit.net.fusion_video_scheme == exp_scheme
            assert lit.loss_type == "zone_l1_total"
            assert lit.lambda_total == pytest.approx(exp_lam)

            if exp_scheme == 3:
                ds = _SyntheticFusionDataset(n=4, scheme=3, seed=11)
                dl = DataLoader(ds, batch_size=2, shuffle=False)
                trainer = L.Trainer(
                    max_epochs=1,
                    accelerator="cpu",
                    devices=1,
                    logger=False,
                    enable_progress_bar=False,
                    enable_model_summary=False,
                    enable_checkpointing=False,
                )
                trainer.fit(lit, train_dataloaders=dl, val_dataloaders=dl)
                assert "val/loss" in trainer.callback_metrics
                assert "val/sum_zone_mae" in trainer.callback_metrics
                assert "val/cancel_ratio" in trainer.callback_metrics
                test_res = trainer.test(lit, dataloaders=dl, verbose=False)[0]
                assert "test/loss" in test_res
                assert "test/sum_zone_mae" in test_res
                assert "test/cancel_ratio" in test_res


# ---------------------------------------------------------------------------
# 6. eval_offline.py seed propagation regression test
# ---------------------------------------------------------------------------
def test_eval_offline_seed_propagation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_wifi, fake_videos = _write_fake_proto_b_ckpts(tmp_path / "proto_b")
    wifi_cfg, video_cfg, fusion_cfg = _make_configs(fake_wifi, fake_videos, scheme=3)
    lit = FusionLitModule(
        net=FusionNetRoleSeparated(wifi_cfg, video_cfg, fusion_cfg),
        optimizer=None,
        scheduler=None,
        compile=False,
        loss_type="zone_l1_total",
        lambda_total=0.2,
    )

    # Create synthetic run dir with .hydra/config.yaml specifying seed=1337
    run_dir = tmp_path / "run_1337"
    ckpt_dir = run_dir / "checkpoints"
    hydra_dir = run_dir / ".hydra"
    ckpt_dir.mkdir(parents=True)
    hydra_dir.mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"seed": 1337}), hydra_dir / "config.yaml")

    ckpt_from_hydra = ckpt_dir / "best.ckpt"
    torch.save({"state_dict": lit.state_dict()}, ckpt_from_hydra)

    ckpt_with_seed = tmp_path / "ckpt_seed_2025.ckpt"
    torch.save({"state_dict": lit.state_dict(), "seed": 2025}, ckpt_with_seed)

    ckpt_with_hp_seed = tmp_path / "ckpt_hp_seed_77.ckpt"
    torch.save({"state_dict": lit.state_dict(), "hyper_parameters": {"seed": 77}}, ckpt_with_hp_seed)

    # Write synthetic gt_counts.mat for Protocol B test split (indices 0..2279)
    n_test = 6
    test_indices = np.array([10, 11, 12, 13, 14, 15], dtype=np.int64)
    gt_counts = np.zeros((2280, 6), dtype=np.int64)
    gt_counts[test_indices, :5] = np.arange(1, n_test * 5 + 1).reshape(n_test, 5)
    gt_counts[:, 5] = gt_counts[:, :5].sum(axis=1)
    scio.savemat(str(tmp_path / "gt_counts.mat"), {"gt_counts": gt_counts})

    class _FakeDM:
        def __init__(self) -> None:
            self.hparams = argparse.Namespace(
                data_dir=str(tmp_path),
                label_file="gt_counts.mat",
                split_protocol="contiguous_guard",
                fusion_video_scheme=3,
                video_list=list(DEFAULT_VIDEO_LIST),
            )
            self.split_indices = {"test": test_indices}
            self._ds = _SyntheticFusionDataset(n=n_test, scheme=3, seed=99)
            self._ds.labels = gt_counts[test_indices, :5].astype(np.float32)

        def prepare_data(self) -> None:
            pass

        def setup(self, stage: str = "test") -> None:
            pass

        def test_dataloader(self) -> DataLoader:
            return DataLoader(self._ds, batch_size=4, shuffle=False)

    orig_instantiate = hydra.utils.instantiate

    def _patched_instantiate(node):
        target = node.get("_target_", "") if hasattr(node, "get") else ""
        if "FusionDataModule" in str(target):
            return _FakeDM()
        return orig_instantiate(node)

    monkeypatch.setattr(eval_offline.hydra.utils, "instantiate", _patched_instantiate)

    base_overrides = [
        f"model.net.wifi_config.pretrained_path={fake_wifi}",
        "model.net.video_config.pretrained_list=["
        + ",".join(f'"{p}"' for p in fake_videos)
        + "]",
    ]

    def _run(ckpt_path: Path, cli_seed=None, extra_overrides=(), npz_path=None):
        args = argparse.Namespace(
            ckpt=str(ckpt_path),
            config_name="train.yaml",
            experiment="proto_b_m03_role_sep",
            override=[*base_overrides, *extra_overrides],
            split="test",
            device="cpu",
            seed=cli_seed,
            save_preds_npz=str(npz_path) if npz_path else None,
        )
        return eval_offline.evaluate_fusion_ckpt(args)

    # 1) Inherit from .hydra/config.yaml (NOT hardcoded default 42)
    npz_out = tmp_path / "preds_m03.npz"
    res_hydra = _run(ckpt_from_hydra, npz_path=npz_out)
    assert res_hydra["seed"] == 1337
    assert res_hydra["seed_source"] == "run_hydra_config"
    assert res_hydra["split_protocol"] == "contiguous_guard"
    assert res_hydra["evaluation_type"] == "real_gt"
    assert isinstance(res_hydra["git_commit"], str) and len(res_hydra["git_commit"]) >= 7
    with np.load(npz_out) as npz:
        assert npz["preds"].shape == (n_test, 5)
        assert npz["targets"].shape == (n_test, 5)
        assert npz["indices"].shape == (n_test,)
        assert np.array_equal(npz["indices"], test_indices)

    # 2) Inherit from ckpt["seed"]
    res_ckpt_seed = _run(ckpt_with_seed)
    assert res_ckpt_seed["seed"] == 2025
    assert res_ckpt_seed["seed_source"] == "checkpoint"

    # 3) Inherit from ckpt["hyper_parameters"]["seed"]
    res_hp_seed = _run(ckpt_with_hp_seed)
    assert res_hp_seed["seed"] == 77
    assert res_hp_seed["seed_source"] == "checkpoint_hparams"

    # 4) Explicit -o seed= overrides inherited metadata (including seed=null and seed=0)
    res_override = _run(ckpt_from_hydra, extra_overrides=["seed=314"])
    assert res_override["seed"] == 314
    assert res_override["seed_source"] == "hydra_override"

    res_override_null = _run(ckpt_from_hydra, extra_overrides=["seed=null"])
    assert res_override_null["seed"] is None
    assert res_override_null["seed_source"] == "hydra_override"

    res_override_zero = _run(ckpt_from_hydra, extra_overrides=["seed=0"])
    assert res_override_zero["seed"] == 0
    assert res_override_zero["seed_source"] == "hydra_override"

    # 5) Explicit --seed overrides both -o seed= and inherited metadata
    res_cli = _run(ckpt_from_hydra, cli_seed=999, extra_overrides=["seed=314"])
    assert res_cli["seed"] == 999
    assert res_cli["seed_source"] == "cli_flag"

    # 6) Regression (R1 P1a): real Lightning checkpoint saved from a seed=1337 run,
    #    copied standalone WITHOUT .hydra/, recovers seed=1337 via on_save_checkpoint.
    lit_seeded = FusionLitModule(
        net=FusionNetRoleSeparated(wifi_cfg, video_cfg, fusion_cfg),
        optimizer=partial(torch.optim.Adam, lr=1e-3),
        scheduler=None,
        compile=False,
        loss_type="zone_l1_total",
        lambda_total=0.2,
        train_seed=1337,
    )
    ds_tiny = _SyntheticFusionDataset(n=2, scheme=3, seed=5)
    dl_tiny = DataLoader(ds_tiny, batch_size=2, shuffle=False)
    trainer_dir = tmp_path / "trainer_seeded"
    trainer = L.Trainer(
        max_epochs=1,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        default_root_dir=str(trainer_dir),
    )
    trainer.fit(lit_seeded, train_dataloaders=dl_tiny, val_dataloaders=dl_tiny)
    saved_ckpt = trainer_dir / "saved_seeded.ckpt"
    trainer.save_checkpoint(str(saved_ckpt))
    standalone_dir = tmp_path / "standalone_only_ckpt"
    standalone_dir.mkdir(parents=True, exist_ok=True)
    standalone_ckpt = standalone_dir / "model.ckpt"
    standalone_ckpt.write_bytes(saved_ckpt.read_bytes())
    assert not (standalone_dir / ".hydra").exists()
    res_standalone = _run(standalone_ckpt)
    assert res_standalone["seed"] == 1337
    assert res_standalone["seed_source"] == "checkpoint"

    # 7) Explicit train_seed=None persists None even if PL_GLOBAL_SEED is set in env
    monkeypatch.setenv("PL_GLOBAL_SEED", "54321")
    lit_unseeded = FusionLitModule(
        net=FusionNetRoleSeparated(wifi_cfg, video_cfg, fusion_cfg),
        optimizer=None,
        scheduler=None,
        compile=False,
        loss_type="zone_l1_total",
        lambda_total=0.2,
        train_seed=None,
    )
    ckpt_payload: Dict = {}
    lit_unseeded.on_save_checkpoint(ckpt_payload)
    assert "seed" in ckpt_payload and ckpt_payload["seed"] is None
    ckpt_explicit_none = tmp_path / "ckpt_explicit_none.ckpt"
    torch.save({"state_dict": lit.state_dict(), **ckpt_payload}, ckpt_explicit_none)
    res_explicit_none = _run(ckpt_explicit_none)
    assert res_explicit_none["seed"] is None
    assert res_explicit_none["seed_source"] == "checkpoint"

    # 8) Regression (R1 P1b): adjacent .hydra/config.yaml with explicit seed: null emits null (NOT 42)
    run_null = tmp_path / "run_null"
    (run_null / "checkpoints").mkdir(parents=True)
    (run_null / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create({"seed": None}), run_null / ".hydra" / "config.yaml")
    ckpt_null_hydra = run_null / "checkpoints" / "best.ckpt"
    torch.save({"state_dict": lit.state_dict()}, ckpt_null_hydra)
    res_null_hydra = _run(ckpt_null_hydra)
    assert res_null_hydra["seed"] is None
    assert res_null_hydra["seed_source"] == "run_hydra_config"

    # 9) Regression (R1 P1c): legacy checkpoint with NO embedded seed and NO .hydra/ emits null (NOT 42)
    legacy_dir = tmp_path / "legacy_no_meta"
    legacy_dir.mkdir(parents=True)
    legacy_ckpt = legacy_dir / "legacy.ckpt"
    torch.save({"state_dict": lit.state_dict()}, legacy_ckpt)
    res_legacy_none = _run(legacy_ckpt)
    assert res_legacy_none["seed"] is None
    assert res_legacy_none["seed_source"] == "unspecified"

    res_legacy_cli = _run(legacy_ckpt, cli_seed=77)
    assert res_legacy_cli["seed"] == 77
    assert res_legacy_cli["seed_source"] == "cli_flag"

    res_legacy_override = _run(legacy_ckpt, extra_overrides=["seed=77"])
    assert res_legacy_override["seed"] == 77
    assert res_legacy_override["seed_source"] == "hydra_override"

    # 10) Regression (R2 P1): resuming via Trainer.fit(..., ckpt_path=parent_ckpt) must NOT let
    #     parent's embedded seed=1337 clobber the current run's explicit seed=42 or seed=None.
    for resume_seed in (42, None):
        lit_resumed = FusionLitModule(
            net=FusionNetRoleSeparated(wifi_cfg, video_cfg, fusion_cfg),
            optimizer=partial(torch.optim.Adam, lr=1e-3),
            scheduler=None,
            compile=False,
            loss_type="zone_l1_total",
            lambda_total=0.2,
        )
        lit_resumed.set_train_seed(resume_seed)
        resumed_dir = tmp_path / f"resumed_seed_{resume_seed}"
        resumed_trainer = L.Trainer(
            max_epochs=2,
            accelerator="cpu",
            devices=1,
            logger=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            enable_checkpointing=False,
            default_root_dir=str(resumed_dir),
        )
        resumed_trainer.fit(
            lit_resumed,
            train_dataloaders=dl_tiny,
            val_dataloaders=dl_tiny,
            ckpt_path=str(saved_ckpt),
            weights_only=False,
        )
        resumed_ckpt = resumed_dir / "resumed.ckpt"
        resumed_trainer.save_checkpoint(str(resumed_ckpt))
        raw_resumed = torch.load(str(resumed_ckpt), map_location="cpu", weights_only=False)
        assert "seed" in raw_resumed and raw_resumed["seed"] == resume_seed
        res_resumed = _run(resumed_ckpt)
        assert res_resumed["seed"] == resume_seed
        assert res_resumed["seed_source"] == "checkpoint"

    # Bare module with no explicit run seed still restores parent seed on load
    lit_bare = FusionLitModule(
        net=FusionNetRoleSeparated(wifi_cfg, video_cfg, fusion_cfg),
        optimizer=None,
        scheduler=None,
        compile=False,
        loss_type="zone_l1_total",
        lambda_total=0.2,
    )
    lit_bare.on_load_checkpoint({"seed": 1337})
    bare_payload: Dict = {}
    lit_bare.on_save_checkpoint(bare_payload)
    assert bare_payload["seed"] == 1337
