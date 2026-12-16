import json
import subprocess
import sys
from pathlib import Path
from typing import Dict

import h5py
import lightning as L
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

from src.callbacks.wdm_visualizer import WDMVisualizer
from src.data.fusion_datamodule import (
    FusionDataModule,
    assert_min_temporal_gap,
    get_protocol_b_splits,
    load_split_indices,
    reconstruct_full_video,
)
from src.models.components.detection_lenet import DetectionLeNet
from src.models.components.detection_resnet import DetectionResNet34
from src.models.components.fusion_net import (
    FusionNet,
    FusionNetDecoder,
    FusionNetMatchedNoWiFi,
)
from src.models.components.fusion_net_nowifi import (
    FusionNetNoWiFi,
    FusionNetNoWiFiEncoder,
)
from src.models.components.pretrained_utils import load_pretrained_state_dict
from src.models.fusion_module import FusionLitModule
from src.train import train
from src.utils import validate_datamodule_model_contract

ROOT = rootutils.find_root(indicator=".project-root")
DATA_DIR = ROOT / "data" / "adca"
PRETRAINED_DIR = DATA_DIR / "trained_models"

WIFI_CKPT = PRETRAINED_DIR / "wifi-lenet-self_attention.pth"
VIDEO_CKPTS = [
    str(PRETRAINED_DIR / "video_resnet_v1_mae2.15.pth"),
    str(PRETRAINED_DIR / "video_resnet_v2_mae0.96.pth"),
    str(PRETRAINED_DIR / "video_resnet_v3_mae5.67.pth"),
    str(PRETRAINED_DIR / "video_resnet_v4_mae1.87.pth"),
    str(PRETRAINED_DIR / "video_resnet_v5_mae3.37.pth"),
]


def _make_wifi_cfg(use_attention: bool = True, freeze: bool = True) -> Dict:
    return {
        "pretrained_path": str(WIFI_CKPT),
        "freeze": freeze,
        "use_attention": use_attention,
    }


def _make_video_cfg(use_attention: bool = True, freeze: bool = True) -> Dict:
    return {
        "pretrained_list": VIDEO_CKPTS,
        "freeze": freeze,
        "use_attention": use_attention,
        "use_pretrained": False,
    }


def _make_fusion_cfg(scheme: int = 3) -> Dict:
    return {
        "fusion_video_scheme": scheme,
        "video_indices": [3, 5, 4, 2, 1],
        "output_size": 5,
    }


# ---------------------------------------------------------------------------
# 1. Pretrained weight loading contracts & WiFi baseline verification
# ---------------------------------------------------------------------------
def test_pretrained_loading_contracts_and_wifi_offline_eval(tmp_path: Path) -> None:
    lenet = DetectionLeNet(output_size=5, use_attention=True)
    missing_w, _ = load_pretrained_state_dict(
        lenet, str(WIFI_CKPT), required_prefixes=("lenet.",)
    )
    assert not [k for k in missing_w if k.startswith("lenet.")]

    for cam_id in (3, 5, 4):
        resnet = DetectionResNet34(output_size=1, use_pretrained=False, use_attention=True)
        ckpt_path = next(p for p in VIDEO_CKPTS if f"resnet_v{cam_id}" in p)
        missing_v, _ = load_pretrained_state_dict(
            resnet, ckpt_path, required_prefixes=("features.", "tse.")
        )
        assert not [k for k in missing_v if k.startswith(("features.", "tse."))]

    # Missing path must fail explicitly
    with pytest.raises(FileNotFoundError):
        load_pretrained_state_dict(lenet, str(tmp_path / "does_not_exist.pth"), required_prefixes=("lenet.",))

    # Missing required prefix / corrupted keys must fail explicitly
    bad_ckpt = tmp_path / "corrupt_keys.pth"
    torch.save({"model": {"unrelated.weight": torch.zeros(2, 2)}}, bad_ckpt)
    with pytest.raises(RuntimeError):
        load_pretrained_state_dict(lenet, str(bad_ckpt), required_prefixes=("lenet.",))

    # Shape mismatch must fail explicitly
    bad_shape_ckpt = tmp_path / "bad_shape.pth"
    torch.save({"model": {"lenet.conv1.weight": torch.zeros(99, 1, 5, 5)}}, bad_shape_ckpt)
    with pytest.raises(RuntimeError):
        load_pretrained_state_dict(lenet, str(bad_shape_ckpt), required_prefixes=("lenet.",))

    # Offline evaluation of WiFi-only checkpoint on Protocol A test set
    out_json = tmp_path / "wifi_proto_a.json"
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "eval_offline.py"),
        "--wifi-only-ckpt",
        str(WIFI_CKPT),
        "--split-protocol",
        "legacy_swap",
        "--split",
        "test",
        "--device",
        "cpu",
        "--output-json",
        str(out_json),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["gt_identity_verified"] is True
    assert report["num_samples"] == 1140
    assert abs(report["metrics"]["total_mae"] - 7.54) < 0.05
    assert abs(report["metrics"]["unseen_mae"] - 2.71) < 0.05


# ---------------------------------------------------------------------------
# 2. Freeze .eval() lock empirical verification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("net_cls", [FusionNet, FusionNetMatchedNoWiFi])
def test_freeze_eval_lock_prevents_bn_and_dropout_drift(net_cls) -> None:
    net = net_cls(
        wifi_config=_make_wifi_cfg(use_attention=True, freeze=True),
        video_config=_make_video_cfg(use_attention=True, freeze=True),
        fusion_config=_make_fusion_cfg(scheme=3),
    )
    lit = FusionLitModule(
        net=net,
        optimizer=lambda params: torch.optim.Adam(params, lr=1e-3),
        scheduler=None,
        compile=False,
    )

    dm = FusionDataModule(
        data_dir=str(DATA_DIR),
        fusion_video_scheme=3,
        video_list=[3, 5, 4, 2, 1],
        split_protocol="legacy_swap",
        batch_size=8,
        num_workers=0,
    )
    dm.setup()
    (wifi_b, vid_b), target_b = next(iter(dm.train_dataloader()))

    # Snapshot frozen params & all BN buffers before training step
    frozen_params_before = {
        name: p.detach().clone()
        for name, p in net.named_parameters()
        if not p.requires_grad
    }
    assert len(frozen_params_before) > 0
    bn_buffers_before = {}
    for mod_name, mod in net.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            bn_buffers_before[f"{mod_name}.running_mean"] = mod.running_mean.detach().clone()
            bn_buffers_before[f"{mod_name}.running_var"] = mod.running_var.detach().clone()
            bn_buffers_before[f"{mod_name}.num_batches_tracked"] = mod.num_batches_tracked.detach().clone()
    assert len(bn_buffers_before) > 0

    # Put model in train mode and verify frozen sub-backbones remain locked in eval mode
    lit.train()
    assert net.lenet.training is False
    for resnet in net.resnet_models:
        assert resnet.training is False
    assert net.fc1.training is True
    assert net.tsd.training is True

    # Two forward passes on frozen extractors under model.train() must be bit-identical (no dropout noise)
    with torch.no_grad():
        wf1 = net.lenet.lenet(wifi_b)
        wf2 = net.lenet.lenet(wifi_b)
        assert torch.equal(wf1, wf2)

        vf1 = net.resnet_models[0].tse(net.resnet_models[0].features(vid_b[:, :3]).flatten(2).transpose(1, 2))
        vf2 = net.resnet_models[0].tse(net.resnet_models[0].features(vid_b[:, :3]).flatten(2).transpose(1, 2))
        assert torch.equal(vf1, vf2)

    # Real forward + backward + optimizer.step()
    opt = torch.optim.Adam([p for p in lit.parameters() if p.requires_grad], lr=1e-3)
    opt.zero_grad()
    loss, _, _ = lit.model_step(((wifi_b, vid_b), target_b))
    loss.backward()
    opt.step()

    for name, before in frozen_params_before.items():
        after = dict(net.named_parameters())[name]
        assert torch.equal(before, after), f"Frozen parameter mutated: {name}"

    for mod_name, mod in net.named_modules():
        if isinstance(mod, nn.BatchNorm2d):
            assert torch.equal(
                bn_buffers_before[f"{mod_name}.running_mean"], mod.running_mean
            ), f"BN running_mean drifted in {mod_name}"
            assert torch.equal(
                bn_buffers_before[f"{mod_name}.running_var"], mod.running_var
            ), f"BN running_var drifted in {mod_name}"
            assert torch.equal(
                bn_buffers_before[f"{mod_name}.num_batches_tracked"], mod.num_batches_tracked
            ), f"BN num_batches_tracked drifted in {mod_name}"


# ---------------------------------------------------------------------------
# 3. Label semantics, metric formulas, and data/model contract checks
# ---------------------------------------------------------------------------
def test_label_semantics_and_metric_formulas() -> None:
    raw_gt = scio.loadmat(str(DATA_DIR / "gt_counts.mat"))["gt_counts"].astype(np.float32)

    for proto in ("legacy_swap", "contiguous_guard"):
        dm = FusionDataModule(
            data_dir=str(DATA_DIR),
            fusion_video_scheme=3,
            video_list=[3, 5, 4, 2, 1],
            split_protocol=proto,
            batch_size=64,
            num_workers=0,
        )
        dm.setup()
        tr_idx = dm.split_indices["train"]
        te_idx = dm.split_indices["test"]

        (w_tr, v_tr), y_tr = next(iter(dm.train_dataloader()))
        assert y_tr.shape[1] == 5
        assert v_tr.shape[1] == 9

        # Verify full dataset labels match raw gt_counts[:, :5] and sum == col 5
        assert np.array_equal(dm.data_train.labels, raw_gt[tr_idx, :5])
        assert np.array_equal(dm.data_test.labels, raw_gt[te_idx, :5])
        assert np.all(dm.data_test.labels.sum(axis=1) == raw_gt[te_idx, 5])

    # Verify FusionLitModule metric math against manual numpy across uneven batches
    class _StubNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fusion_video_scheme = 3
            self.video_list = [3, 5, 4, 2, 1]
            self.output_size = 5
            self.bias = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return x[0] + self.bias

    stub = _StubNet()
    lit = FusionLitModule(net=stub, optimizer=None, scheduler=None, compile=False)

    rng = np.random.default_rng(123)
    preds_all = rng.uniform(0.0, 20.0, size=(13, 5)).astype(np.float32)
    targets_all = rng.uniform(1.0, 20.0, size=(13, 5)).astype(np.float32)

    batches = [
        ((torch.from_numpy(preds_all[:6]), None), torch.from_numpy(targets_all[:6])),
        ((torch.from_numpy(preds_all[6:]), None), torch.from_numpy(targets_all[6:])),
    ]
    lit.on_test_start()
    for b_idx, batch in enumerate(batches):
        lit.test_step(batch, b_idx)

    # Check computed torchmetrics against manual numpy
    for i in range(5):
        exp_mae = float(np.mean(np.abs(preds_all[:, i] - targets_all[:, i])))
        exp_mse = float(np.mean((preds_all[:, i] - targets_all[:, i]) ** 2))
        assert abs(lit.test_metrics[f"s{i + 1}_mae"].compute().item() - exp_mae) < 1e-5
        assert abs(lit.test_metrics[f"s{i + 1}_mse"].compute().item() - exp_mse) < 1e-5

    tot_p = preds_all.sum(axis=1)
    tot_t = targets_all.sum(axis=1)
    exp_tot_mae = float(np.mean(np.abs(tot_p - tot_t)))
    exp_tot_mape = float(np.mean(np.abs(tot_p - tot_t) / np.maximum(tot_t, 1e-6)) * 100.0)
    exp_tot_acc = 100.0 - exp_tot_mape
    # seen cameras [3, 5, 4] -> 0-based [2, 4, 3]; unseen -> [0, 1] (S1+S2)
    exp_seen_mae = float(np.mean(np.abs(preds_all[:, [2, 4, 3]].sum(axis=1) - targets_all[:, [2, 4, 3]].sum(axis=1))))
    exp_unseen_mae = float(np.mean(np.abs(preds_all[:, [0, 1]].sum(axis=1) - targets_all[:, [0, 1]].sum(axis=1))))

    assert abs(lit.test_metrics["total_mae"].compute().item() - exp_tot_mae) < 1e-5
    assert abs(lit.test_metrics["total_mape"].compute().item() - exp_tot_mape) < 1e-5
    assert abs(lit.test_metrics["total_acc"].compute().item() - exp_tot_acc) < 1e-5
    assert abs(lit.test_metrics["seen_mae"].compute().item() - exp_seen_mae) < 1e-5
    assert abs(lit.test_metrics["unseen_mae"].compute().item() - exp_unseen_mae) < 1e-5

    # Contract check catches mismatches
    dm_bad = FusionDataModule(data_dir=str(DATA_DIR), fusion_video_scheme=1)
    with pytest.raises(ValueError):
        validate_datamodule_model_contract(dm_bad, lit)


# ---------------------------------------------------------------------------
# 4. Protocol B zero-leakage mathematical verification
# ---------------------------------------------------------------------------
def test_protocol_b_zero_leakage_and_video_reconstruction() -> None:
    trainidx, testidx = load_split_indices(str(DATA_DIR / "trainidx15rand.mat"))
    full_v3 = reconstruct_full_video(str(DATA_DIR / "imgdata"), "crop", 3, trainidx, testidx)

    orig_tr = np.asarray(torch.load(DATA_DIR / "imgdata" / "crop_video3_80x160_train.pt", map_location="cpu", weights_only=False))
    orig_te = np.asarray(torch.load(DATA_DIR / "imgdata" / "crop_video3_80x160_test.pt", map_location="cpu", weights_only=False))
    assert np.array_equal(full_v3[trainidx], orig_tr)
    assert np.array_equal(full_v3[testidx], orig_te)

    tr_idx, va_idx, te_idx = get_protocol_b_splits()
    assert len(tr_idx) == 1216
    assert len(va_idx) == 228
    assert len(te_idx) == 532

    gap_tv = assert_min_temporal_gap(tr_idx, va_idx, min_gap=76, pair_name="train vs val")
    gap_tt = assert_min_temporal_gap(tr_idx, te_idx, min_gap=76, pair_name="train vs test")
    gap_vt = assert_min_temporal_gap(va_idx, te_idx, min_gap=76, pair_name="val vs test")
    assert min(gap_tv, gap_tt, gap_vt) >= 76

    # 60s sliding-window overlap ratio is strictly 0.0%
    def _window_overlap(a: np.ndarray, b: np.ndarray, w: int = 60) -> float:
        # [t - w + 1, t] and [t - w//2, t + w//2] both require |t_a - t_b| < w to overlap
        return float(np.mean(np.abs(a[:, None] - b[None, :]) < w))

    assert _window_overlap(tr_idx, va_idx, 60) == 0.0
    assert _window_overlap(tr_idx, te_idx, 60) == 0.0
    assert _window_overlap(va_idx, te_idx, 60) == 0.0


# ---------------------------------------------------------------------------
# 5. Branch switches, parameter parity, Hydra configs, visualizer & E2E smoke
# ---------------------------------------------------------------------------
def test_use_attention_false_and_matched_nowifi_budget() -> None:
    wifi_x = torch.randn(2, 1, 140, 80)
    vid_x = torch.randn(2, 9, 80, 160)

    models_no_attn = [
        FusionNet(_make_wifi_cfg(use_attention=False), _make_video_cfg(use_attention=False), _make_fusion_cfg(3)),
        FusionNetDecoder(_make_wifi_cfg(use_attention=False), _make_video_cfg(use_attention=False), _make_fusion_cfg(3)),
        FusionNetNoWiFi(_make_video_cfg(use_attention=False), _make_fusion_cfg(3)),
        FusionNetNoWiFiEncoder(_make_video_cfg(use_attention=False), _make_fusion_cfg(3)),
        FusionNetMatchedNoWiFi(_make_wifi_cfg(use_attention=False), _make_video_cfg(use_attention=False), _make_fusion_cfg(3)),
    ]
    for m in models_no_attn:
        m.eval()
        with torch.no_grad():
            out = m((wifi_x, vid_x))
        assert out.shape == (2, 5)

    m_wifi = FusionNet(_make_wifi_cfg(True), _make_video_cfg(True), _make_fusion_cfg(3))
    m_matched = FusionNetMatchedNoWiFi(_make_wifi_cfg(True), _make_video_cfg(True), _make_fusion_cfg(3))

    total_wifi = sum(p.numel() for p in m_wifi.parameters())
    total_matched = sum(p.numel() for p in m_matched.parameters())
    trainable_wifi = sum(p.numel() for p in m_wifi.parameters() if p.requires_grad)
    trainable_matched = sum(p.numel() for p in m_matched.parameters() if p.requires_grad)
    modules_wifi = [n for n, _ in m_wifi.named_modules()]
    modules_matched = [n for n, _ in m_matched.named_modules()]

    print(
        f"MatchedNoWiFi parity -> total_params: {total_matched} (FusionNet={total_wifi}), "
        f"trainable_params: {trainable_matched} (FusionNet={trainable_wifi}), "
        f"named_modules_count: {len(modules_matched)}"
    )
    assert total_wifi == total_matched
    assert trainable_wifi == trainable_matched
    assert modules_wifi == modules_matched
    assert m_wifi.fc1.weight.shape == m_matched.fc1.weight.shape == (1024, 46900)
    assert m_wifi.fc2.weight.shape == m_matched.fc2.weight.shape
    assert m_wifi.fc3.weight.shape == m_matched.fc3.weight.shape

    # Strict WiFi input invariance on real data batch (zeros vs real WDM vs 1e4 noise)
    dm = FusionDataModule(
        data_dir=str(DATA_DIR),
        fusion_video_scheme=3,
        video_list=[3, 5, 4, 2, 1],
        split_protocol="legacy_swap",
        batch_size=4,
        num_workers=0,
    )
    dm.setup()
    (real_wifi, real_vid), _ = next(iter(dm.train_dataloader()))

    torch.manual_seed(0)
    noise_wifi = torch.randn_like(real_wifi) * 1e4
    zero_wifi = torch.zeros_like(real_wifi)

    for mode_name, is_train in [("eval", False), ("train", True)]:
        m_matched.train(is_train)
        with torch.no_grad():
            torch.manual_seed(777)
            out_zero = m_matched((zero_wifi, real_vid))
            torch.manual_seed(777)
            out_real = m_matched((real_wifi, real_vid))
            torch.manual_seed(777)
            out_noise = m_matched((noise_wifi, real_vid))
        assert torch.equal(out_zero, out_real), f"WiFi invariance failed (zero vs real) in {mode_name}"
        assert torch.equal(out_zero, out_noise), f"WiFi invariance failed (zero vs 1e4 noise) in {mode_name}"
        print(f"WiFi invariance ({mode_name} mode) max_diff=0.0 (torch.equal True)")


def test_hydra_experiment_configs_and_wdm_visualizer(tmp_path: Path) -> None:
    config_dir = str(ROOT / "configs")
    expected_lr = {
        "train_fusion_nowifi_encoder": (1e-4, "fusion_nowifi_encoder"),
        "proto_a_hdanet": (1e-3, "proto_a_hdanet"),
        "proto_b_hdanet": (1e-3, "proto_b_hdanet"),
    }
    for exp_name, (lr_val, tb_name) in expected_lr.items():
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(config_name="train.yaml", overrides=[f"experiment={exp_name}"])
        assert not any("." in str(k) for k in cfg.keys()), f"Dotted literal key found in {exp_name}"
        assert cfg.model.optimizer.lr == pytest.approx(lr_val)
        assert cfg.logger.tensorboard.name == tb_name

    # WDMVisualizer logs Heatmap & Input Images even when geography_map.png is missing
    vis = WDMVisualizer(background_image_path=str(tmp_path / "missing_map.png"), images_num=3)
    assert vis.background_image is None
    from lightning.pytorch.loggers import TensorBoardLogger

    tb_logger = TensorBoardLogger(save_dir=str(tmp_path), name="vis_test")
    class _FakeTrainer:
        logger = tb_logger
        global_step = 0

    raw_wdm = torch.rand(2, 1, 140, 80) * 5.0
    raw_wdm_copy = raw_wdm.clone()
    raw_imgs = torch.rand(2, 9, 80, 160)
    vis.on_validation_batch_start(_FakeTrainer(), None, ((raw_wdm, raw_imgs), torch.zeros(2, 5)), 0)
    assert torch.equal(raw_wdm, raw_wdm_copy)
    tb_logger.experiment.close()


def test_end_to_end_cpu_smoke_proto_a_and_proto_b(tmp_path: Path) -> None:
    config_dir = str(ROOT / "configs")

    # Protocol A 1-epoch smoke -> save last.ckpt -> eval_offline
    proto_a_dir = tmp_path / "proto_a"
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg_a = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=["experiment=proto_a_hdanet", "~logger"],
        )
    with open_dict(cfg_a):
        cfg_a.paths.root_dir = str(ROOT)
        cfg_a.paths.output_dir = str(proto_a_dir)
        cfg_a.paths.log_dir = str(proto_a_dir)
        cfg_a.trainer.accelerator = "cpu"
        cfg_a.trainer.devices = 1
        cfg_a.trainer.max_epochs = 1
        cfg_a.trainer.limit_train_batches = 1
        cfg_a.trainer.limit_test_batches = 1
        cfg_a.data.batch_size = 8
        cfg_a.data.num_workers = 0
        cfg_a.extras.print_config = False
        cfg_a.extras.enforce_tags = False

    HydraConfig().set_config(cfg_a)
    metrics_a, _ = train(cfg_a)
    ckpt_a = proto_a_dir / "checkpoints" / "last.ckpt"
    assert ckpt_a.exists()
    assert "test/total_mae" in metrics_a

    json_a = tmp_path / "eval_a.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval_offline.py"),
            "--ckpt",
            str(ckpt_a),
            "--experiment",
            "proto_a_hdanet",
            "--device",
            "cpu",
            "-o",
            "data.batch_size=128",
            "--output-json",
            str(json_a),
        ],
        cwd=str(ROOT),
        check=True,
    )
    rep_a = json.loads(json_a.read_text(encoding="utf-8"))
    assert rep_a["split_protocol"] == "legacy_swap"
    assert rep_a["num_samples"] == 1140

    # Protocol B 1-epoch smoke -> save best & last ckpt -> eval_offline
    proto_b_dir = tmp_path / "proto_b"
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg_b = compose(
            config_name="train.yaml",
            return_hydra_config=True,
            overrides=["experiment=proto_b_hdanet", "~logger"],
        )
    with open_dict(cfg_b):
        cfg_b.paths.root_dir = str(ROOT)
        cfg_b.paths.output_dir = str(proto_b_dir)
        cfg_b.paths.log_dir = str(proto_b_dir)
        cfg_b.trainer.accelerator = "cpu"
        cfg_b.trainer.devices = 1
        cfg_b.trainer.min_epochs = 1
        cfg_b.trainer.max_epochs = 1
        cfg_b.trainer.limit_train_batches = 1
        cfg_b.trainer.limit_val_batches = 1
        cfg_b.trainer.limit_test_batches = 1
        cfg_b.data.batch_size = 8
        cfg_b.data.num_workers = 0
        cfg_b.extras.print_config = False
        cfg_b.extras.enforce_tags = False

    HydraConfig().set_config(cfg_b)
    metrics_b, _ = train(cfg_b)
    ckpt_b = proto_b_dir / "checkpoints" / "last.ckpt"
    assert ckpt_b.exists()
    assert "val/total_mae" in metrics_b
    assert "test/total_mae" in metrics_b

    json_b = tmp_path / "eval_b.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval_offline.py"),
            "--ckpt",
            str(ckpt_b),
            "--experiment",
            "proto_b_hdanet",
            "--device",
            "cpu",
            "-o",
            "data.batch_size=128",
            "--output-json",
            str(json_b),
        ],
        cwd=str(ROOT),
        check=True,
    )
    rep_b = json.loads(json_b.read_text(encoding="utf-8"))
    assert rep_b["split_protocol"] == "contiguous_guard"
    assert rep_b["num_samples"] == 532

    # Smoke test scripts/pretrain_unimodal.py on Protocol B (wifi, 1 epoch)
    pretrain_dir = tmp_path / "pretrain_b"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "pretrain_unimodal.py"),
            "--modality",
            "wifi",
            "--epochs",
            "1",
            "--batch-size",
            "128",
            "--device",
            "cpu",
            "--output-dir",
            str(pretrain_dir),
        ],
        cwd=str(ROOT),
        check=True,
    )
    pre_summary = json.loads((pretrain_dir / "pretrain_summary.json").read_text(encoding="utf-8"))
    assert pre_summary["splits"] == {"train": 1216, "val": 228, "test": 532}
    assert Path(pre_summary["artifacts"]["wifi"]["ckpt_path"]).exists()