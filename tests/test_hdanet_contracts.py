import json
import subprocess
import sys
from pathlib import Path
from typing import Dict

import hydra
import lightning as L
import numpy as np
import pytest
import rootutils
import scipy.io as scio
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import open_dict
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.callbacks.warmup_callbacks import WarmupEarlyStopping, WarmupModelCheckpoint
from src.callbacks.wdm_visualizer import WDMVisualizer
from src.data.fusion_datamodule import (
    FusionDataModule,
    assert_min_temporal_gap,
    get_protocol_b_splits,
    load_labels_array,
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
from src.models.components.pretrained_utils import (
    _resolve_video_ckpt_path,
    load_pretrained_state_dict,
)
from src.models.fusion_module import FusionLitModule
from src.train import train
from src.utils import validate_datamodule_model_contract

ROOT = rootutils.find_root(indicator=".project-root")
DATA_DIR = ROOT / "data" / "adca"
PRETRAINED_DIR = DATA_DIR / "trained_models"

WIFI_CKPT = PRETRAINED_DIR / "wifi_lenet5_sa.pth"
VIDEO_CKPTS = [
    str(PRETRAINED_DIR / f"video_resnet34_v{i}_sa.pth") for i in range(1, 6)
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
    }


def _make_fusion_cfg(scheme: int = 3) -> Dict:
    return {
        "fusion_video_scheme": scheme,
        "video_indices": [3, 5, 4, 2, 1],
        "output_size": 5,
    }


def _write_fake_proto_b_ckpts(out_dir: Path, cameras=(1, 2, 3, 4, 5)) -> tuple[str, list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    wifi_path = out_dir / "wifi_lenet_sa_proto_b.pth"
    wifi_model = DetectionLeNet(output_size=5, use_attention=True)
    torch.save(
        {
            "model": wifi_model.state_dict(),
            "split_protocol": "contiguous_guard",
            "modality": "wifi",
        },
        wifi_path,
    )
    video_paths: list[str] = []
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


# ---------------------------------------------------------------------------
# 1. Pretrained weight loading contracts & original author checkpoint eval
# ---------------------------------------------------------------------------
def test_pretrained_loading_contracts_and_author_offline_eval(tmp_path: Path) -> None:
    # WiFi author checkpoint: exact 22 keys, zero missing, zero unexpected
    lenet = DetectionLeNet(output_size=5, use_attention=True)
    assert len(lenet.state_dict()) == 22
    missing_w, unexpected_w = load_pretrained_state_dict(
        lenet, str(WIFI_CKPT), required_prefixes=("conv1.", "conv2.", "tse.")
    )
    assert missing_w == []
    assert unexpected_w == []
    assert not hasattr(lenet, "lenet")

    # Dict format compatibility: {"model": sd}, {"state_dict": sd}, and bare sd
    sample_sd = lenet.state_dict()
    for name, payload in [
        ("wrapped_model.pth", {"model": sample_sd}),
        ("wrapped_sd.pth", {"state_dict": sample_sd}),
        ("bare_sd.pth", sample_sd),
    ]:
        p = tmp_path / name
        torch.save(payload, p)
        m, u = load_pretrained_state_dict(
            DetectionLeNet(output_size=5, use_attention=True),
            str(p),
            required_prefixes=("conv1.", "conv2.", "tse."),
        )
        assert m == [] and u == []

    # Regex boundary check for _resolve_video_ckpt_path
    ambiguous = [
        "/tmp/video_resnet34_v10_sa.pth",
        "/tmp/video_resnet_v1_proto_b.pth",
        "/tmp/video_resnet34_v3_sa.pth",
    ]
    assert _resolve_video_ckpt_path(ambiguous, 1) == "/tmp/video_resnet_v1_proto_b.pth"
    assert _resolve_video_ckpt_path(ambiguous, 3) == "/tmp/video_resnet34_v3_sa.pth"
    with pytest.raises(FileNotFoundError):
        _resolve_video_ckpt_path(["/tmp/video_resnet34_v10_sa.pth"], 1)

    # Video author checkpoints: all 5 load with exact 308 keys, zero missing, zero unexpected
    trainidx, testidx = load_split_indices(str(DATA_DIR / "trainidx15rand.mat"))
    labels_all = load_labels_array(str(DATA_DIR / "gt_counts.mat"))
    req_v = ("conv1.", "conv2.", "conv3.", "conv4.", "conv5.", "tse5.")
    for cam_id in range(1, 6):
        resnet = DetectionResNet34(output_size=1, use_attention=True)
        assert len(resnet.state_dict()) == 308
        ckpt_path = _resolve_video_ckpt_path(VIDEO_CKPTS, cam_id)
        missing_v, unexpected_v = load_pretrained_state_dict(
            resnet, ckpt_path, required_prefixes=req_v
        )
        assert missing_v == [], f"Camera {cam_id} missing keys: {missing_v}"
        assert unexpected_v == [], f"Camera {cam_id} unexpected keys: {unexpected_v}"

        resnet.eval()
        vid_te = np.asarray(
            torch.load(
                DATA_DIR / "imgdata" / f"crop_video{cam_id}_80x160_test.pt",
                map_location="cpu",
                weights_only=False,
            )
        )
        with torch.no_grad():
            sample_out = resnet(torch.from_numpy(vid_te[:8]).float())
        assert sample_out.shape == (8, 1)
        assert torch.isfinite(sample_out).all()

        if cam_id == 3:
            preds_list = []
            with torch.no_grad():
                for start in range(0, len(vid_te), 128):
                    batch = torch.from_numpy(vid_te[start : start + 128]).float()
                    preds_list.append(resnet(batch).numpy())
            v3_preds = np.concatenate(preds_list, axis=0).squeeze(1)
            v3_gt = labels_all[testidx, cam_id - 1]
            v3_mae = float(np.mean(np.abs(v3_preds - v3_gt)))
            v3_mse = float(np.mean((v3_preds - v3_gt) ** 2))
            print(
                f"Author video_resnet34_v3_sa.pth Protocol A test (N={len(v3_gt)}): "
                f"MAE={v3_mae:.4f}, MSE={v3_mse:.4f}"
            )
            assert abs(v3_mae - 3.9316) < 0.05

    # Missing path must fail explicitly
    with pytest.raises(FileNotFoundError):
        load_pretrained_state_dict(
            lenet, str(tmp_path / "does_not_exist.pth"), required_prefixes=("conv1.", "conv2.")
        )

    # Missing required prefix / corrupted keys must fail explicitly
    bad_ckpt = tmp_path / "corrupt_keys.pth"
    torch.save({"model": {"unrelated.weight": torch.zeros(2, 2)}}, bad_ckpt)
    with pytest.raises(RuntimeError):
        load_pretrained_state_dict(lenet, str(bad_ckpt), required_prefixes=("conv1.", "conv2."))

    # Shape mismatch must fail explicitly
    bad_shape_ckpt = tmp_path / "bad_shape.pth"
    torch.save({"model": {"conv1.weight": torch.zeros(99, 1, 5, 5)}}, bad_shape_ckpt)
    with pytest.raises(RuntimeError):
        load_pretrained_state_dict(lenet, str(bad_shape_ckpt), required_prefixes=("conv1.",))

    # Offline evaluation of original author WiFi-only checkpoint on Protocol A test set
    # Pass path WITHOUT .npz suffix to verify suffix normalization matches JSON preds_npz 100%
    out_json = tmp_path / "wifi_proto_a.json"
    out_npz_raw = tmp_path / "wifi_proto_a_preds"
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
        "--save-preds-npz",
        str(out_npz_raw),
    ]
    subprocess.run(cmd, cwd=str(ROOT), check=True)
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["gt_identity_verified"] is True
    assert report["num_samples"] == 1140
    m = report["metrics"]
    exp_sum_zone = sum(m[f"s{i}_mae"] for i in range(1, 6))
    exp_cancel = 1.0 - m["total_mae"] / max(exp_sum_zone, 1e-12)
    assert m["sum_zone_mae"] == pytest.approx(exp_sum_zone, rel=1e-6)
    assert m["cancel_ratio"] == pytest.approx(exp_cancel, rel=1e-6)
    print(
        f"Author wifi_lenet5_sa.pth Protocol A test (N=1140): "
        f"total_mae={m['total_mae']:.4f}, total_mse={m['total_mse']:.4f}, "
        f"seen_mae={m['seen_mae']:.4f}, unseen_mae(S1+S2)={m['unseen_mae']:.4f}, "
        f"sum_zone_mae={m['sum_zone_mae']:.4f}, cancel_ratio={m['cancel_ratio']:.4f}, "
        f"s1..s5_mae={[round(m[f's{i}_mae'], 4) for i in range(1, 6)]}"
    )

    out_npz = Path(report["preds_npz"])
    assert out_npz == tmp_path / "wifi_proto_a_preds.npz"
    assert out_npz.exists()
    with np.load(out_npz) as npz:
        assert npz["preds"].shape == (1140, 5)
        assert npz["targets"].shape == (1140, 5)
        assert npz["gt_total_raw"].shape == (1140,)
        assert npz["indices"].shape == (1140,)
        assert np.array_equal(npz["seen_cameras"], np.array([3, 5, 4]))
        assert np.array_equal(npz["unseen_indices"], np.array([0, 1]))
        assert np.isfinite(npz["preds"]).all()


# ---------------------------------------------------------------------------
# 2. Protocol B leakage guards (P1-1)
# ---------------------------------------------------------------------------
def test_protocol_b_pretrained_leakage_guards(tmp_path: Path) -> None:
    lenet = DetectionLeNet(output_size=5, use_attention=True)
    resnet = DetectionResNet34(output_size=1, use_attention=True)

    # Missing Protocol B checkpoint must fail with pretrain_unimodal.py hint
    with pytest.raises(FileNotFoundError, match="pretrain_unimodal.py"):
        load_pretrained_state_dict(
            lenet,
            str(tmp_path / "missing_proto_b.pth"),
            required_prefixes=("conv1.", "conv2.", "tse."),
            expected_split_protocol="contiguous_guard",
        )

    # Author pickled nn.Module Protocol A weights must be rejected under Protocol B
    with pytest.raises(RuntimeError, match="Split protocol mismatch"):
        load_pretrained_state_dict(
            lenet,
            str(WIFI_CKPT),
            required_prefixes=("conv1.", "conv2.", "tse."),
            expected_split_protocol="contiguous_guard",
        )
    v3_author = _resolve_video_ckpt_path(VIDEO_CKPTS, 3, expected_split_protocol="contiguous_guard")
    with pytest.raises(RuntimeError, match="Split protocol mismatch"):
        load_pretrained_state_dict(
            resnet,
            v3_author,
            required_prefixes=("conv1.", "conv2.", "conv3.", "conv4.", "conv5.", "tse5."),
            expected_split_protocol="contiguous_guard",
        )

    # Dict checkpoint without split_protocol or with legacy_swap must be rejected
    no_meta = tmp_path / "no_meta.pth"
    torch.save({"model": lenet.state_dict()}, no_meta)
    with pytest.raises(RuntimeError, match="Split protocol mismatch"):
        load_pretrained_state_dict(
            lenet,
            str(no_meta),
            required_prefixes=("conv1.", "conv2.", "tse."),
            expected_split_protocol="contiguous_guard",
        )

    wrong_meta = tmp_path / "wrong_meta.pth"
    torch.save({"model": lenet.state_dict(), "split_protocol": "legacy_swap"}, wrong_meta)
    with pytest.raises(RuntimeError, match="Split protocol mismatch"):
        load_pretrained_state_dict(
            lenet,
            str(wrong_meta),
            required_prefixes=("conv1.", "conv2.", "tse."),
            expected_split_protocol="contiguous_guard",
        )

    # validate_datamodule_model_contract rejects Protocol A model under Protocol B datamodule
    dm_b = FusionDataModule(
        data_dir=str(DATA_DIR),
        fusion_video_scheme=3,
        video_list=[3, 5, 4, 2, 1],
        split_protocol="contiguous_guard",
    )
    author_net = FusionNet(_make_wifi_cfg(), _make_video_cfg(), _make_fusion_cfg(3))
    author_lit = FusionLitModule(net=author_net, optimizer=None, scheduler=None, compile=False)
    with pytest.raises(ValueError, match="Protocol B leakage guard"):
        validate_datamodule_model_contract(dm_b, author_lit)

    # Even if a caller spoofs expected_split_protocol, legacy filenames are still blocked
    class _SpoofNet(nn.Module):
        fusion_video_scheme = 3
        video_list = [3, 5, 4, 2, 1]
        output_size = 5
        _wifi_pretrained_path = str(WIFI_CKPT)
        _wifi_expected_split_protocol = "contiguous_guard"
        _video_pretrained_list = VIDEO_CKPTS
        _video_expected_split_protocol = "contiguous_guard"

    spoof_lit = FusionLitModule(net=_SpoofNet(), optimizer=None, scheduler=None, compile=False)
    with pytest.raises(ValueError, match="legacy Protocol A WiFi weight"):
        validate_datamodule_model_contract(dm_b, spoof_lit)

    # Verify all 4 proto_b_*.yaml default to logs/pretrain_proto_b/* and contiguous_guard,
    # and instantiate cleanly when valid contiguous_guard checkpoints exist.
    config_dir = str(ROOT / "configs")
    fake_wifi, fake_videos = _write_fake_proto_b_ckpts(tmp_path / "pretrain_proto_b")
    for exp_name in ("proto_b_hdanet", "proto_b_decoder", "proto_b_matched_nowifi", "proto_b_nowifi"):
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(config_name="train.yaml", overrides=[f"experiment={exp_name}"])
        with open_dict(cfg):
            cfg.paths.root_dir = str(ROOT)
        assert cfg.model.net.video_config.expected_split_protocol == "contiguous_guard"
        for p in cfg.model.net.video_config.pretrained_list:
            assert "logs/pretrain_proto_b/video_resnet_v" in str(p)
        if exp_name != "proto_b_nowifi":
            assert cfg.model.net.wifi_config.expected_split_protocol == "contiguous_guard"
            assert "logs/pretrain_proto_b/wifi_lenet_sa_proto_b.pth" in str(
                cfg.model.net.wifi_config.pretrained_path
            )

        with open_dict(cfg):
            cfg.model.net.video_config.pretrained_list = fake_videos
            if exp_name != "proto_b_nowifi":
                cfg.model.net.wifi_config.pretrained_path = fake_wifi
        dm = hydra.utils.instantiate(cfg.data)
        lit = hydra.utils.instantiate(cfg.model)
        validate_datamodule_model_contract(dm, lit)
    # Standalone eval_offline.py --wifi-only-ckpt must also refuse author weights under Protocol B
    bad_eval = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval_offline.py"),
            "--wifi-only-ckpt",
            str(WIFI_CKPT),
            "--split-protocol",
            "contiguous_guard",
            "--split",
            "test",
            "--device",
            "cpu",
            "--output-json",
            str(tmp_path / "should_fail.json"),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    assert bad_eval.returncode != 0
    assert "Split protocol mismatch" in (bad_eval.stderr + bad_eval.stdout)

    print("Protocol B leakage guards verified across all 4 proto_b_* configs and eval_offline CLI.")


# ---------------------------------------------------------------------------
# 3. Freeze .eval() lock empirical verification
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

    lit.train()
    assert net.lenet.training is False
    for resnet in net.resnet_models:
        assert resnet.training is False
    assert net.fc1.training is True
    for fcvideo in net.fcvideo_list:
        assert fcvideo.training is True
    for tsd in net.tsd_list:
        assert tsd.training is True

    with torch.no_grad():
        wf1 = net.lenet.extract_features(wifi_b)
        wf2 = net.lenet.extract_features(wifi_b)
        assert torch.equal(wf1, wf2)

        vf1 = net.resnet_models[0].extract_features(vid_b[:, :3])
        vf2 = net.resnet_models[0].extract_features(vid_b[:, :3])
        assert torch.equal(vf1, vf2)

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
# 4. Label semantics, metric formulas, and data/model contract checks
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
            shuffle_train=False,
        )
        dm.setup()
        tr_idx = dm.split_indices["train"]
        te_idx = dm.split_indices["test"]

        (w_tr, v_tr), y_tr = next(iter(dm.train_dataloader()))
        assert y_tr.shape[1] == 5
        assert v_tr.shape[1] == 9
        assert np.array_equal(y_tr.numpy(), raw_gt[tr_idx[:64], :5])

        assert np.array_equal(dm.data_train.labels, raw_gt[tr_idx, :5])
        assert np.array_equal(dm.data_test.labels, raw_gt[te_idx, :5])
        assert np.all(dm.data_test.labels.sum(axis=1) == raw_gt[te_idx, 5])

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
    exp_seen_mae = float(
        np.mean(np.abs(preds_all[:, [2, 4, 3]].sum(axis=1) - targets_all[:, [2, 4, 3]].sum(axis=1)))
    )
    exp_unseen_mae = float(
        np.mean(np.abs(preds_all[:, [0, 1]].sum(axis=1) - targets_all[:, [0, 1]].sum(axis=1)))
    )

    assert abs(lit.test_metrics["total_mae"].compute().item() - exp_tot_mae) < 1e-5
    assert abs(lit.test_metrics["total_mape"].compute().item() - exp_tot_mape) < 1e-5
    assert abs(lit.test_metrics["total_acc"].compute().item() - exp_tot_acc) < 1e-5
    assert abs(lit.test_metrics["seen_mae"].compute().item() - exp_seen_mae) < 1e-5
    assert abs(lit.test_metrics["unseen_mae"].compute().item() - exp_unseen_mae) < 1e-5

    dm_bad = FusionDataModule(data_dir=str(DATA_DIR), fusion_video_scheme=1)
    with pytest.raises(ValueError):
        validate_datamodule_model_contract(dm_bad, lit)


# ---------------------------------------------------------------------------
# 5. Protocol B zero-leakage mathematical verification
# ---------------------------------------------------------------------------
def test_protocol_b_zero_leakage_and_video_reconstruction() -> None:
    trainidx, testidx = load_split_indices(str(DATA_DIR / "trainidx15rand.mat"))
    full_v3 = reconstruct_full_video(str(DATA_DIR / "imgdata"), "crop", 3, trainidx, testidx)

    orig_tr = np.asarray(
        torch.load(DATA_DIR / "imgdata" / "crop_video3_80x160_train.pt", map_location="cpu", weights_only=False)
    )
    orig_te = np.asarray(
        torch.load(DATA_DIR / "imgdata" / "crop_video3_80x160_test.pt", map_location="cpu", weights_only=False)
    )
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

    def _window_overlap(a: np.ndarray, b: np.ndarray, w: int = 60) -> float:
        return float(np.mean(np.abs(a[:, None] - b[None, :]) < w))

    assert _window_overlap(tr_idx, va_idx, 60) == 0.0
    assert _window_overlap(tr_idx, te_idx, 60) == 0.0
    assert _window_overlap(va_idx, te_idx, 60) == 0.0


# ---------------------------------------------------------------------------
# 6. Branch switches, parameter parity, warmup callbacks, Hydra & E2E smoke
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

    assert len(m_wifi.fcvideo_list) == 3
    assert len(m_wifi.tsd_list) == 3
    assert len(m_matched.fcvideo_list) == 3
    assert len(m_matched.tsd_list) == 3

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


def test_warmup_callbacks_guard_and_last_ckpt_regression(tmp_path: Path) -> None:
    class _StubLit(L.LightningModule):
        def __init__(self, metrics_seq):
            super().__init__()
            self.layer = nn.Linear(2, 1)
            self.metrics_seq = metrics_seq

        def training_step(self, batch, batch_idx):
            return self.layer(batch[0]).sum()

        def validation_step(self, batch, batch_idx):
            val = self.metrics_seq[self.current_epoch]
            self.log("val/total_mae", torch.tensor(val, dtype=torch.float32), on_epoch=True)

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.0)

    class _RecordingWarmupCheckpoint(WarmupModelCheckpoint):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.epoch_records = []

        def _record(self, trainer):
            if trainer.sanity_checking:
                return
            last_path = Path(self.dirpath) / "last.ckpt"
            last_meta = None
            if last_path.exists():
                raw = torch.load(last_path, map_location="cpu", weights_only=False)
                last_meta = (raw["epoch"], raw["global_step"])
            self.epoch_records.append(
                {
                    "epoch": trainer.current_epoch,
                    "global_step": trainer.global_step,
                    "last_meta": last_meta,
                    "best_model_path": self.best_model_path,
                    "best_model_score": (
                        float(self.best_model_score) if self.best_model_score is not None else None
                    ),
                }
            )

        def on_train_epoch_end(self, trainer, pl_module):
            super().on_train_epoch_end(trainer, pl_module)
            if self._should_save_on_train_epoch_end(trainer):
                self._record(trainer)

        def on_validation_end(self, trainer, pl_module):
            super().on_validation_end(trainer, pl_module)
            if not self._should_save_on_train_epoch_end(trainer):
                self._record(trainer)

    dl = DataLoader(TensorDataset(torch.zeros(2, 2), torch.zeros(2, 1)), batch_size=2)

    # Case A: warmup period (epoch 0/1/2 < min_epoch=3) must persist fresh last.ckpt every epoch
    # while leaving best_model_path empty; epochs 3/4 update best normally.
    dir_a = tmp_path / "case_a"
    cb_a = _RecordingWarmupCheckpoint(
        dirpath=str(dir_a),
        filename="best-ep{epoch}",
        monitor="val/total_mae",
        mode="min",
        save_top_k=1,
        save_last=True,
        min_epoch=3,
    )
    trainer_a = L.Trainer(
        max_epochs=5,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[cb_a],
    )
    trainer_a.fit(_StubLit([0.1, 0.2, 0.3, 4.0, 3.0]), train_dataloaders=dl, val_dataloaders=dl)
    print(f"Warmup Case A records: {cb_a.epoch_records}")
    assert len(cb_a.epoch_records) == 5
    for rec in cb_a.epoch_records:
        ep = rec["epoch"]
        assert rec["last_meta"] == (ep, ep + 1), f"Stale/missing last.ckpt in Case A at epoch {ep}: {rec}"
        if ep < 3:
            assert rec["best_model_path"] == "", f"Best set during warmup epoch {ep}: {rec}"
        else:
            assert rec["best_model_path"] != "", f"Best not set at epoch {ep}: {rec}"
    assert Path(cb_a.best_model_path).exists()
    assert float(cb_a.best_model_score) == pytest.approx(3.0, abs=1e-5)

    # Case B: fake valley during warmup (epoch 1 = 0.5), best post-warmup at epoch 2 = 2.0,
    # followed by worsening epochs 3/4/5 -> best stays at epoch 2, last.ckpt advances to epoch 5 step 6.
    dir_b = tmp_path / "case_b"
    cb_b = _RecordingWarmupCheckpoint(
        dirpath=str(dir_b),
        filename="best-ep{epoch}",
        monitor="val/total_mae",
        mode="min",
        save_top_k=1,
        save_last=True,
        min_epoch=2,
    )
    es_b = WarmupEarlyStopping(
        monitor="val/total_mae",
        mode="min",
        patience=10,
        min_epoch=2,
    )
    trainer_b = L.Trainer(
        max_epochs=6,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[cb_b, es_b],
    )
    trainer_b.fit(_StubLit([1.0, 0.5, 2.0, 3.0, 4.0, 5.0]), train_dataloaders=dl, val_dataloaders=dl)
    print(f"Warmup Case B records: {cb_b.epoch_records}, es_wait={es_b.wait_count}")

    assert float(cb_b.best_model_score) == pytest.approx(2.0, abs=1e-5)
    best_ckpt_b = torch.load(cb_b.best_model_path, map_location="cpu", weights_only=False)
    last_ckpt_b = torch.load(dir_b / "last.ckpt", map_location="cpu", weights_only=False)
    assert best_ckpt_b["epoch"] == 2
    assert last_ckpt_b["epoch"] == 5
    assert last_ckpt_b["global_step"] == 6
    assert es_b.wait_count == 3

    # Case C: save_last="link" must still save real latest epoch rather than linking stale top-k
    dir_c = tmp_path / "case_c"
    cb_c = WarmupModelCheckpoint(
        dirpath=str(dir_c),
        filename="best-ep{epoch}",
        monitor="val/total_mae",
        mode="min",
        save_top_k=1,
        save_last="link",
        min_epoch=2,
    )
    L.Trainer(
        max_epochs=5,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[cb_c],
    ).fit(_StubLit([1.0, 0.5, 2.0, 3.0, 4.0]), train_dataloaders=dl, val_dataloaders=dl)
    last_ckpt_c = torch.load(dir_c / "last.ckpt", map_location="cpu", weights_only=False)
    best_ckpt_c = torch.load(cb_c.best_model_path, map_location="cpu", weights_only=False)
    assert best_ckpt_c["epoch"] == 2
    assert last_ckpt_c["epoch"] == 4
    assert last_ckpt_c["global_step"] == 5

    # Case D: EarlyStopping triggers after min_epoch with patience=2
    dir_d = tmp_path / "case_d"
    cb_d = WarmupModelCheckpoint(
        dirpath=str(dir_d),
        filename="best-ep{epoch}",
        monitor="val/total_mae",
        mode="min",
        save_top_k=1,
        save_last=True,
        min_epoch=5,
    )
    es_d = WarmupEarlyStopping(monitor="val/total_mae", mode="min", patience=2, min_epoch=5)
    L.Trainer(
        max_epochs=10,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[cb_d, es_d],
    ).fit(
        _StubLit([0.01, 0.02, 0.03, 0.04, 0.05, 5.0, 4.0, 6.0, 7.0, 8.0]),
        train_dataloaders=dl,
        val_dataloaders=dl,
    )
    assert float(cb_d.best_model_score) == pytest.approx(4.0, abs=1e-5)
    assert es_d.stopped_epoch == 8
    last_ckpt_d = torch.load(dir_d / "last.ckpt", map_location="cpu", weights_only=False)
    assert last_ckpt_d["epoch"] == 8

    # Case E: short smoke run (max_epochs <= min_epoch) automatically unlocks top-k saving
    smoke_ckpt = WarmupModelCheckpoint(
        dirpath=str(tmp_path / "smoke_ckpts"),
        filename="smoke-best",
        monitor="val/total_mae",
        mode="min",
        save_top_k=1,
        save_last=True,
        min_epoch=20,
    )
    L.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[smoke_ckpt],
    ).fit(_StubLit([3.0, 2.0]), train_dataloaders=dl, val_dataloaders=dl)
    assert float(smoke_ckpt.best_model_score) == pytest.approx(2.0, abs=1e-5)
    assert Path(smoke_ckpt.best_model_path).exists()


def test_hydra_experiment_configs_and_wdm_visualizer(tmp_path: Path) -> None:
    config_dir = str(ROOT / "configs")
    fake_wifi, fake_videos = _write_fake_proto_b_ckpts(tmp_path / "pretrain_proto_b")
    all_experiments = [
        "proto_a_hdanet",
        "proto_a_matched_nowifi",
        "proto_a_decoder",
        "proto_a_nowifi",
        "proto_b_hdanet",
        "proto_b_matched_nowifi",
        "proto_b_decoder",
        "proto_b_nowifi",
        "train_fusion",
        "train_fusion_decoder",
        "train_fusion_nowifi",
        "train_fusion_nowifi_encoder",
    ]
    expected_lr = {
        "train_fusion_nowifi_encoder": (1e-4, "fusion_nowifi_encoder"),
        "proto_a_hdanet": (1e-3, "proto_a_hdanet"),
        "proto_b_hdanet": (1e-3, "proto_b_hdanet"),
    }
    for exp_name in all_experiments:
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base="1.3", config_dir=config_dir):
            cfg = compose(
                config_name="train.yaml",
                return_hydra_config=True,
                overrides=[f"experiment={exp_name}"],
            )
        with open_dict(cfg):
            cfg.paths.root_dir = str(ROOT)
            cfg.paths.output_dir = str(tmp_path / exp_name)
            cfg.paths.log_dir = str(tmp_path / exp_name)
            cfg.trainer.accelerator = "cpu"
            cfg.trainer.devices = 1
            if exp_name.startswith("proto_b_"):
                cfg.model.net.video_config.pretrained_list = fake_videos
                if exp_name != "proto_b_nowifi":
                    cfg.model.net.wifi_config.pretrained_path = fake_wifi
        HydraConfig().set_config(cfg)

        assert not any("." in str(k) for k in cfg.keys()), f"Dotted literal key found in {exp_name}"
        assert cfg.data.shuffle_train is False
        if exp_name in expected_lr:
            lr_val, tb_name = expected_lr[exp_name]
            assert cfg.model.optimizer.lr == pytest.approx(lr_val)
            assert cfg.logger.tensorboard.name == tb_name

        dm = hydra.utils.instantiate(cfg.data)
        lit = hydra.utils.instantiate(cfg.model)
        validate_datamodule_model_contract(dm, lit)
        hydra.utils.instantiate(cfg.trainer)
        if exp_name.startswith("proto_b_"):
            mc = hydra.utils.instantiate(cfg.callbacks.model_checkpoint)
            es = hydra.utils.instantiate(cfg.callbacks.early_stopping)
            assert isinstance(mc, WarmupModelCheckpoint) and mc.min_epoch == 20
            assert isinstance(es, WarmupEarlyStopping) and es.min_epoch == 20
        elif exp_name.startswith("proto_a_"):
            mc = hydra.utils.instantiate(cfg.callbacks.model_checkpoint)
            assert type(mc) is ModelCheckpoint
            assert cfg.callbacks.early_stopping is None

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
    npz_a = tmp_path / "eval_a.npz"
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
            "--save-preds-npz",
            str(npz_a),
        ],
        cwd=str(ROOT),
        check=True,
    )
    rep_a = json.loads(json_a.read_text(encoding="utf-8"))
    assert rep_a["split_protocol"] == "legacy_swap"
    assert rep_a["num_samples"] == 1140
    assert "sum_zone_mae" in rep_a["metrics"] and "cancel_ratio" in rep_a["metrics"]
    with np.load(npz_a) as npz:
        assert npz["preds"].shape == (1140, 5)
        assert npz["indices"].shape == (1140,)

    # Smoke test scripts/pretrain_unimodal.py on Protocol B (wifi, 2 epochs, min_select_epoch clamped)
    pretrain_dir = tmp_path / "pretrain_b"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "pretrain_unimodal.py"),
            "--modality",
            "wifi",
            "--epochs",
            "2",
            "--min-select-epoch",
            "20",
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
    assert pre_summary["artifacts"]["wifi"]["effective_min_select_epoch"] == 2
    assert pre_summary["artifacts"]["wifi"]["best_epoch"] == 2
    wifi_proto_b_ckpt = Path(pre_summary["artifacts"]["wifi"]["ckpt_path"])
    assert wifi_proto_b_ckpt.exists()

    # Generate valid contiguous_guard video checkpoints separately so real wifi_proto_b_ckpt stays intact
    _, fake_vid_ckpts = _write_fake_proto_b_ckpts(tmp_path / "proto_b_vid")
    vid_list_override = "model.net.video_config.pretrained_list=[" + ",".join(
        f'"{p}"' for p in fake_vid_ckpts
    ) + "]"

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
        cfg_b.model.net.wifi_config.pretrained_path = str(wifi_proto_b_ckpt)
        cfg_b.model.net.video_config.pretrained_list = fake_vid_ckpts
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
            "-o",
            f"model.net.wifi_config.pretrained_path={wifi_proto_b_ckpt}",
            "-o",
            vid_list_override,
            "--output-json",
            str(json_b),
        ],
        cwd=str(ROOT),
        check=True,
    )
    rep_b = json.loads(json_b.read_text(encoding="utf-8"))
    assert rep_b["split_protocol"] == "contiguous_guard"
    assert rep_b["num_samples"] == 532
