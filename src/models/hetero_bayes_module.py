"""Lightning modules for Route 1 heteroscedastic Bayesian fusion and DetGate control.

Designed for full compatibility with both Lightning 2.5.4 and 2.6.0 (no 2.6-only APIs).
"""

from __future__ import annotations

from functools import partial
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from lightning import LightningModule

try:
    from omegaconf import DictConfig, ListConfig, OmegaConf
except ImportError:  # pragma: no cover - optional fallback when omegaconf is absent
    DictConfig = None  # type: ignore[assignment,misc]
    ListConfig = None  # type: ignore[assignment,misc]
    OmegaConf = None  # type: ignore[assignment]


def _to_plain_python(obj: Any) -> Any:
    """Recursively convert OmegaConf containers to plain Python types for weights_only=True loading."""
    if OmegaConf is not None and (
        (DictConfig is not None and isinstance(obj, DictConfig))
        or (ListConfig is not None and isinstance(obj, ListConfig))
    ):
        return _to_plain_python(OmegaConf.to_container(obj, resolve=True))
    if isinstance(obj, dict):
        sanitized = {k: _to_plain_python(v) for k, v in obj.items()}
        # Preserve Lightning's AttributeDict subclass when present without re-introducing OmegaConf nodes
        if type(obj).__name__ == "AttributeDict":
            return type(obj)(sanitized)
        return sanitized
    if isinstance(obj, list):
        return [_to_plain_python(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_plain_python(v) for v in obj)
    return obj


def _sanitize_module_hparams(target: Any) -> None:
    """Convert any OmegaConf containers inside ``_hparams`` / ``_hparams_initial`` to plain Python."""
    if target is None:
        return
    for attr in ("_hparams", "_hparams_initial"):
        val = getattr(target, attr, None)
        if isinstance(val, dict):
            cleaned = _to_plain_python(val)
            val.clear()
            val.update(cleaned)

from src.data.sensor_corruptions import (
    DEFAULT_VIDEO_NORM_MODE,
    apply_train_corruption,
    apply_val_seen_corruption,
)


def beta_nll_loss(
    mu: torch.Tensor,
    log_var: torch.Tensor,
    target: torch.Tensor,
    beta: float = 0.5,
    log_var_min: float = -4.0,
    log_var_max: float = 6.0,
) -> torch.Tensor:
    """Beta-NLL loss (Seitzer et al., ICLR 2022).

    ``L = E[ sg(exp(s)^beta) * 0.5 * (exp(-s) * (y - mu)^2 + s) ]``.
    """
    s = torch.clamp(log_var, min=log_var_min, max=log_var_max)
    nll = 0.5 * (torch.exp(-s) * (target - mu) ** 2 + s)
    if float(beta) != 0.0:
        weight = torch.exp(s).detach().pow(float(beta))
        nll = weight * nll
    return nll.mean()


class _EpochZoneErrorAccumulator:
    """Exact epoch-level accumulator for 5-zone MAE, SumMAE, TotalMAE, seen/unseen MAE."""

    def __init__(self, num_zones: int = 5) -> None:
        self.num_zones = int(num_zones)
        self.reset()

    def reset(self) -> None:
        self.count = 0
        self.zone_abs_sum: Optional[torch.Tensor] = None
        self.total_abs_sum: float = 0.0
        self.seen_abs_sum: float = 0.0
        self.unseen_abs_sum: float = 0.0

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        seen_indices: List[int],
        unseen_indices: List[int],
    ) -> None:
        p = preds.detach().to(torch.float64)
        t = targets.detach().to(torch.float64)
        abs_err = torch.abs(p - t)
        zone_sum = abs_err.sum(dim=0).cpu()
        if self.zone_abs_sum is None:
            self.zone_abs_sum = zone_sum
        else:
            self.zone_abs_sum += zone_sum
        self.total_abs_sum += float(torch.abs(p.sum(dim=1) - t.sum(dim=1)).sum().item())
        if seen_indices:
            self.seen_abs_sum += float(
                torch.abs(p[:, seen_indices].sum(dim=1) - t[:, seen_indices].sum(dim=1)).sum().item()
            )
        if unseen_indices:
            self.unseen_abs_sum += float(
                torch.abs(p[:, unseen_indices].sum(dim=1) - t[:, unseen_indices].sum(dim=1))
                .sum()
                .item()
            )
        self.count += int(t.shape[0])

    def compute(self) -> Dict[str, float]:
        denom = float(max(self.count, 1))
        if self.zone_abs_sum is None:
            zone_maes = [0.0] * self.num_zones
        else:
            zone_maes = [float(v / denom) for v in self.zone_abs_sum.tolist()]
        sum_zone_mae = float(sum(zone_maes))
        total_mae = float(self.total_abs_sum / denom)
        seen_mae = float(self.seen_abs_sum / denom)
        unseen_mae = float(self.unseen_abs_sum / denom)
        cancel_ratio = float(1.0 - total_mae / max(sum_zone_mae, 1e-12))
        out = {f"s{i + 1}_mae": zone_maes[i] for i in range(self.num_zones)}
        out.update(
            {
                "sum_zone_mae": sum_zone_mae,
                "total_mae": total_mae,
                "seen_mae": seen_mae,
                "unseen_mae": unseen_mae,
                "cancel_ratio": cancel_ratio,
            }
        )
        return out


class HeteroBayesLitModule(LightningModule):
    """LightningModule for ``HeteroBayesFusionNet`` with Beta-NLL + fused L1 training.

    Monitors ``val/mixed_sum_mae = 0.5 * (val/clean_sum_mae + val/corrupt_sum_mae)``,
    where validation corruption uses deterministic SEEN-family transforms ONLY.
    """

    def __init__(
        self,
        net: Optional[torch.nn.Module],
        optimizer: Any,
        scheduler: Any = None,
        compile: bool = False,
        beta_nll: float = 0.5,
        lambda_fused: float = 1.0,
        lambda_vis_nll: float = 1.0,
        lambda_wifi_nll: float = 1.0,
        lambda_fused_nll: float = 0.5,
        corrupt_prob: float = 0.4,
        wifi_corrupt_prob: float = 0.25,
        wifi_scale_min: float = 0.25,
        wifi_scale_max: float = 0.85,
        wifi_spatial_mask_prob: float = 0.0,
        val_corrupt_prob: float = 0.5,
        val_wifi_corrupt_prob: float = 0.25,
        val_corrupt_seed: int = 20261221,
        video_norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
        fit_cue_stats_on_start: bool = True,
        cue_stats_max_batches: Optional[int] = None,
    ) -> None:
        if not (0.0 < float(wifi_scale_min) <= float(wifi_scale_max)):
            raise ValueError(
                f"Expected 0 < wifi_scale_min <= wifi_scale_max, got ({wifi_scale_min}, {wifi_scale_max})."
            )
        if not (0.0 <= float(wifi_spatial_mask_prob) <= 1.0):
            raise ValueError(
                f"Expected 0 <= wifi_spatial_mask_prob <= 1, got {wifi_spatial_mask_prob}."
            )
        super().__init__()
        self._optimizer_factory = optimizer
        self._scheduler_factory = scheduler
        self.save_hyperparameters(logger=False, ignore=["net", "optimizer", "scheduler"])
        self.net = net

        self.num_zones = int(getattr(self.net, "output_size", 5)) if self.net is not None else 5
        self.visible_zone_indices = list(getattr(self.net, "visible_zone_indices", [2, 4, 3]))
        self.blind_zone_indices = list(getattr(self.net, "blind_zone_indices", [0, 1]))

        self._val_clean_acc = _EpochZoneErrorAccumulator(self.num_zones)
        self._val_corrupt_acc = _EpochZoneErrorAccumulator(self.num_zones)
        self._test_clean_acc = _EpochZoneErrorAccumulator(self.num_zones)
        self._val_gen: Optional[torch.Generator] = None

    def forward(self, x: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return self.net(x)

    def _compute_loss(
        self, out: Dict[str, torch.Tensor], targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        lv_min = float(getattr(self.net, "log_var_min", -4.0))
        lv_max = float(getattr(self.net, "log_var_max", 6.0))
        beta = float(self.hparams.beta_nll)

        l_fused = F.l1_loss(out["preds"], targets)
        if self.visible_zone_indices:
            y_vis = targets[:, self.visible_zone_indices]
            l_vis_nll = beta_nll_loss(
                out["mu_v"],
                out["log_var_v"],
                y_vis,
                beta=beta,
                log_var_min=lv_min,
                log_var_max=lv_max,
            )
        else:
            l_vis_nll = l_fused.new_zeros(())

        scale_w_by_alpha = bool(getattr(self.net, "scale_wifi_var_by_alpha", False))
        use_alpha_calib = bool(getattr(self.net, "use_alpha_calib", False))
        gain_mode = str(getattr(self.net, "gain_mode", "identity"))
        if scale_w_by_alpha:
            if use_alpha_calib and gain_mode != "identity" and self.visible_zone_indices:
                alpha_min = float(getattr(self.net, "alpha_min", 0.3))
                alpha_max = float(getattr(self.net, "alpha_max", 3.0))
                lv_w_min = lv_min + 2.0 * math.log(alpha_min)
                lv_w_max = lv_max + 2.0 * math.log(alpha_max)
            else:
                lv_w_min = lv_min
                lv_w_max = lv_max
            lv_f_min = min(lv_min, lv_w_min) - math.log(2.0)
            lv_f_max = max(lv_max, lv_w_max)
            s_w_for_loss = out.get("log_var_w_eff", out["log_var_w"])
            l_wifi_nll = beta_nll_loss(
                out["mu_w_cal"],
                s_w_for_loss,
                targets,
                beta=beta,
                log_var_min=lv_w_min,
                log_var_max=lv_w_max,
            )
            l_fused_nll = beta_nll_loss(
                out["preds"],
                out["log_var_fused"],
                targets,
                beta=beta,
                log_var_min=lv_f_min,
                log_var_max=lv_f_max,
            )
        else:
            l_wifi_nll = beta_nll_loss(
                out["mu_w_cal"],
                out["log_var_w"],
                targets,
                beta=beta,
                log_var_min=lv_min,
                log_var_max=lv_max,
            )
            l_fused_nll = beta_nll_loss(
                out["preds"],
                out["log_var_fused"],
                targets,
                beta=beta,
                # Analytical lower bound of closed-form inverse-variance fusion:
                # -logaddexp(-s_v, -s_w) >= log_var_min - ln(2)
                log_var_min=lv_min - math.log(2.0),
                log_var_max=lv_max,
            )

        total = (
            float(self.hparams.lambda_fused) * l_fused
            + float(self.hparams.lambda_vis_nll) * l_vis_nll
            + float(self.hparams.lambda_wifi_nll) * l_wifi_nll
            + float(self.hparams.lambda_fused_nll) * l_fused_nll
        )
        return total, {
            "fused_l1": l_fused,
            "vis_nll": l_vis_nll,
            "wifi_nll": l_wifi_nll,
            "fused_nll": l_fused_nll,
        }

    def _maybe_fit_cue_stats(self) -> None:
        if not bool(self.hparams.fit_cue_stats_on_start):
            return
        if self.net is None:
            return
        default_cues = bool(getattr(self.net, "use_quality_cues", False))
        needs_cues = bool(
            getattr(self.net, "use_vis_quality_cues", default_cues)
            or getattr(self.net, "use_wifi_quality_cues", default_cues)
        )
        if not needs_cues:
            return
        fitted_buf = getattr(self.net, "cue_stats_fitted", None)
        if fitted_buf is not None and bool(fitted_buf.item()):
            return
        dm = getattr(self.trainer, "datamodule", None)
        loader = None
        if dm is not None and hasattr(dm, "train_dataloader"):
            try:
                loader = dm.train_dataloader()
            except Exception:
                loader = None
        if loader is None:
            loader = getattr(self.trainer, "train_dataloader", None)
        if loader is not None:
            self.net.fit_cue_stats(
                loader,
                device=self.device,
                max_batches=self.hparams.cue_stats_max_batches,
            )

    def _sanitize_checkpoint_hparams(self) -> None:
        _sanitize_module_hparams(self)
        dm = getattr(self.trainer, "datamodule", None) if self._trainer is not None else None
        if dm is not None:
            _sanitize_module_hparams(dm)

    def on_fit_start(self) -> None:
        self._sanitize_checkpoint_hparams()
        self._maybe_fit_cue_stats()

    def on_train_start(self) -> None:
        self._sanitize_checkpoint_hparams()
        self._maybe_fit_cue_stats()

    def extract_r1_net_config(self) -> Optional[Dict[str, Any]]:
        """Return plain-Python effective network config for weights_only=True checkpoint recovery."""
        net = self.net
        if net is None:
            return None
        cls_name = net.__class__.__name__
        if cls_name not in ("HeteroBayesFusionNet", "DetGateFusionNet"):
            return None
        cfg: Dict[str, Any] = {
            "net_class": str(cls_name),
            "fusion_video_scheme": int(getattr(net, "fusion_video_scheme", 3)),
            "video_list": [int(c) for c in list(getattr(net, "video_list", [3, 5, 4, 2, 1]))],
            "output_size": int(getattr(net, "output_size", 5)),
        }
        bool_keys = (
            "use_quality_cues",
            "use_vis_quality_cues",
            "use_wifi_quality_cues",
            "use_wifi_energy_deficit_cue",
            "use_alpha_calib",
            "scale_wifi_var_by_alpha",
        )
        str_keys = ("gain_mode", "video_norm_mode")
        float_keys = (
            "lambda_alpha",
            "alpha_min",
            "alpha_max",
            "equal_ridge_weight",
            "eps_alpha",
            "log_var_min",
            "log_var_max",
            "cue_eps",
        )
        int_keys = ("hidden_dim", "wifi_proj_dim")
        for k in bool_keys:
            if hasattr(net, k):
                cfg[k] = bool(getattr(net, k))
        for k in str_keys:
            if hasattr(net, k):
                cfg[k] = str(getattr(net, k))
        for k in float_keys:
            if hasattr(net, k):
                cfg[k] = float(getattr(net, k))
        for k in int_keys:
            if hasattr(net, k):
                cfg[k] = int(getattr(net, k))
        if hasattr(net, "video_norm_mode"):
            cfg["rgb_norm_mode"] = str(getattr(net, "video_norm_mode"))
        return _to_plain_python(cfg)

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Strip OmegaConf containers and embed plain-Python ``r1_net_config`` for safe recovery."""
        self._sanitize_checkpoint_hparams()
        for key in ("hyper_parameters", "datamodule_hyper_parameters", "lr_schedulers"):
            if key in checkpoint:
                checkpoint[key] = _to_plain_python(checkpoint[key])
        r1_net_cfg = self.extract_r1_net_config()
        if r1_net_cfg is not None:
            checkpoint["r1_net_config"] = r1_net_cfg

    def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> torch.Tensor:
        (wifi, video), targets = batch
        wifi_c, video_c = apply_train_corruption(
            wifi,
            video,
            corrupt_prob=float(self.hparams.corrupt_prob),
            wifi_corrupt_prob=float(self.hparams.wifi_corrupt_prob),
            wifi_scale_min=float(self.hparams.wifi_scale_min),
            wifi_scale_max=float(self.hparams.wifi_scale_max),
            wifi_spatial_mask_prob=float(self.hparams.wifi_spatial_mask_prob),
            norm_mode=str(self.hparams.video_norm_mode),
        )
        out = self.net.forward_dict((wifi_c, video_c))
        loss, parts = self._compute_loss(out, targets)

        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        for name, val in parts.items():
            self.log(f"train/{name}", val, on_step=False, on_epoch=True, prog_bar=False)
        if "alpha_t" in out:
            self.log(
                "train/alpha_t",
                out["alpha_t"].mean(),
                on_step=False,
                on_epoch=True,
                prog_bar=False,
            )
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_clean_acc.reset()
        self._val_corrupt_acc.reset()
        gen_device = self.device if self.device.type in ("cpu", "cuda") else torch.device("cpu")
        self._val_gen = torch.Generator(device=gen_device)
        self._val_gen.manual_seed(int(self.hparams.val_corrupt_seed))

    def validation_step(self, batch: Tuple[Any, Any], batch_idx: int) -> None:
        (wifi, video), targets = batch
        clean_out = self.net.forward_dict((wifi, video))
        self._val_clean_acc.update(
            clean_out["preds"],
            targets,
            self.visible_zone_indices,
            self.blind_zone_indices,
        )

        # Deterministic SEEN-family validation corruption ONLY
        wifi_c, video_c = apply_val_seen_corruption(
            wifi,
            video,
            seed=int(self.hparams.val_corrupt_seed) + int(batch_idx),
            corrupt_prob=float(self.hparams.val_corrupt_prob),
            wifi_corrupt_prob=float(self.hparams.val_wifi_corrupt_prob),
            wifi_scale_min=float(self.hparams.wifi_scale_min),
            wifi_scale_max=float(self.hparams.wifi_scale_max),
            wifi_spatial_mask_prob=float(self.hparams.wifi_spatial_mask_prob),
            norm_mode=str(self.hparams.video_norm_mode),
            generator=self._val_gen,
        )
        corrupt_out = self.net.forward_dict((wifi_c, video_c))
        self._val_corrupt_acc.update(
            corrupt_out["preds"],
            targets,
            self.visible_zone_indices,
            self.blind_zone_indices,
        )

    def on_validation_epoch_end(self) -> None:
        clean_m = self._val_clean_acc.compute()
        corrupt_m = self._val_corrupt_acc.compute()
        mixed_sum_mae = 0.5 * (clean_m["sum_zone_mae"] + corrupt_m["sum_zone_mae"])
        mixed_total_mae = 0.5 * (clean_m["total_mae"] + corrupt_m["total_mae"])

        self.log("val/clean_sum_mae", clean_m["sum_zone_mae"], prog_bar=False)
        self.log("val/corrupt_sum_mae", corrupt_m["sum_zone_mae"], prog_bar=False)
        self.log("val/mixed_sum_mae", mixed_sum_mae, prog_bar=True)
        self.log("val/clean_total_mae", clean_m["total_mae"], prog_bar=False)
        self.log("val/corrupt_total_mae", corrupt_m["total_mae"], prog_bar=False)
        self.log("val/mixed_total_mae", mixed_total_mae, prog_bar=False)
        self.log("val/total_mae", clean_m["total_mae"], prog_bar=True)
        self.log("val/sum_zone_mae", clean_m["sum_zone_mae"], prog_bar=False)
        self.log("val/seen_mae", clean_m["seen_mae"], prog_bar=False)
        self.log("val/unseen_mae", clean_m["unseen_mae"], prog_bar=False)
        self.log("val/cancel_ratio", clean_m["cancel_ratio"], prog_bar=False)
        for i in range(self.num_zones):
            self.log(f"val/s{i + 1}_mae", clean_m[f"s{i + 1}_mae"], prog_bar=False)

    def on_test_epoch_start(self) -> None:
        self._test_clean_acc.reset()

    def test_step(self, batch: Tuple[Any, Any], batch_idx: int) -> None:
        (wifi, video), targets = batch
        out = self.net.forward_dict((wifi, video))
        self._test_clean_acc.update(
            out["preds"],
            targets,
            self.visible_zone_indices,
            self.blind_zone_indices,
        )

    def on_test_epoch_end(self) -> None:
        m = self._test_clean_acc.compute()
        for key, value in m.items():
            self.log(f"test/{key}", value, prog_bar=(key in ("total_mae", "sum_zone_mae")))

    def setup(self, stage: str) -> None:
        if bool(self.hparams.compile) and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        opt_factory = self._optimizer_factory
        sched_factory = self._scheduler_factory
        optimizer = opt_factory(params=trainable_params)
        if sched_factory is not None:
            scheduler_partial = sched_factory
            if (
                isinstance(scheduler_partial, partial)
                and scheduler_partial.func is torch.optim.lr_scheduler.SequentialLR
            ):
                child_partials = scheduler_partial.keywords.get("schedulers", [])
                raw_milestones = _to_plain_python(scheduler_partial.keywords.get("milestones", []))
                milestones = [int(m) for m in raw_milestones]
                instantiated_children = [p(optimizer=optimizer) for p in child_partials]
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    optimizer=optimizer,
                    schedulers=instantiated_children,
                    milestones=milestones,
                )
            else:
                scheduler = scheduler_partial(optimizer=optimizer)

            lr_scheduler_config: Dict[str, Any] = {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            }
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                lr_scheduler_config["monitor"] = "val/mixed_sum_mae"
            return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}
        return {"optimizer": optimizer}


class DetGateLitModule(HeteroBayesLitModule):
    """Equal-capacity deterministic-gate LightningModule trained STRICTLY with L1 loss."""

    def __init__(
        self,
        net: Optional[torch.nn.Module],
        optimizer: Any,
        scheduler: Any = None,
        compile: bool = False,
        corrupt_prob: float = 0.4,
        wifi_corrupt_prob: float = 0.25,
        wifi_scale_min: float = 0.25,
        wifi_scale_max: float = 0.85,
        wifi_spatial_mask_prob: float = 0.0,
        val_corrupt_prob: float = 0.5,
        val_wifi_corrupt_prob: float = 0.25,
        val_corrupt_seed: int = 20261221,
        video_norm_mode: str = DEFAULT_VIDEO_NORM_MODE,
        fit_cue_stats_on_start: bool = True,
        cue_stats_max_batches: Optional[int] = None,
    ) -> None:
        super().__init__(
            net=net,
            optimizer=optimizer,
            scheduler=scheduler,
            compile=compile,
            beta_nll=0.0,
            lambda_fused=1.0,
            lambda_vis_nll=0.0,
            lambda_wifi_nll=0.0,
            lambda_fused_nll=0.0,
            corrupt_prob=corrupt_prob,
            wifi_corrupt_prob=wifi_corrupt_prob,
            wifi_scale_min=wifi_scale_min,
            wifi_scale_max=wifi_scale_max,
            wifi_spatial_mask_prob=wifi_spatial_mask_prob,
            val_corrupt_prob=val_corrupt_prob,
            val_wifi_corrupt_prob=val_wifi_corrupt_prob,
            val_corrupt_seed=val_corrupt_seed,
            video_norm_mode=video_norm_mode,
            fit_cue_stats_on_start=fit_cue_stats_on_start,
            cue_stats_max_batches=cue_stats_max_batches,
        )

    def _compute_loss(
        self, out: Dict[str, torch.Tensor], targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        l_fused = F.l1_loss(out["preds"], targets)
        return l_fused, {"fused_l1": l_fused}


__all__ = ["DetGateLitModule", "HeteroBayesLitModule", "beta_nll_loss"]
