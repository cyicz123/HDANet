from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from lightning import LightningModule
from omegaconf import OmegaConf
from torchmetrics import MeanAbsoluteError, MeanMetric

from src.data.causal_calib_datamodule import to_native_python


def _sanitize_factory(factory: Any) -> Any:
    """Recursively convert OmegaConf containers inside ``functools.partial`` kwargs."""
    if isinstance(factory, partial):
        new_args = tuple(_sanitize_factory(a) for a in factory.args)
        new_kwargs = {k: _sanitize_factory(v) for k, v in factory.keywords.items()}
        return partial(factory.func, *new_args, **new_kwargs)
    if OmegaConf.is_config(factory):
        return to_native_python(factory)
    if isinstance(factory, list):
        return [_sanitize_factory(v) for v in factory]
    if isinstance(factory, tuple):
        return tuple(_sanitize_factory(v) for v in factory)
    if isinstance(factory, dict):
        return {str(k): _sanitize_factory(v) for k, v in factory.items()}
    return factory


class RidgeCalibLitModule(LightningModule):
    """LightningModule for Route 3 spillover-decoupled differentiable ridge calibration."""

    def __init__(
        self,
        net: Optional[torch.nn.Module],
        optimizer: Any = None,
        scheduler: Any = None,
        compile: bool = False,
        loss_vis_weight: float = 1.0,
        loss_blind_weight: float = 1.0,
        lambda_tv: float = 0.01,
        lambda_ent: float = 0.0,
        lambda_alpha_smooth: float = 0.05,
        split_protocol: str = "contiguous_guard",
        window_len: int = 15,
        pad_mode: str = "truncate_mask",
    ) -> None:
        super().__init__()
        self.net = net
        self._optimizer_factory = _sanitize_factory(optimizer)
        self._scheduler_factory = _sanitize_factory(scheduler)

        compile = bool(compile)
        loss_vis_weight = float(loss_vis_weight)
        loss_blind_weight = float(loss_blind_weight)
        lambda_tv = float(lambda_tv)
        lambda_ent = float(lambda_ent)
        lambda_alpha_smooth = float(lambda_alpha_smooth)
        split_protocol = str(split_protocol)
        window_len = int(window_len)
        pad_mode = str(pad_mode)

        # Exclude non-tensor callables/partials so checkpoints pass torch.load(weights_only=True)
        self.save_hyperparameters(logger=False, ignore=["net", "optimizer", "scheduler"])

        if self.net is not None:
            self.output_size = int(self.net.output_size)
            self.seen_indices: List[int] = [int(i) for i in self.net.seen_indices]
            self.unseen_indices: List[int] = [int(i) for i in self.net.unseen_indices]
            self.video_list: List[int] = [int(v) for v in self.net.video_list]
            self.fusion_video_scheme = int(self.net.fusion_video_scheme)

            contract = self.build_eval_contract()
            for key, val in contract.items():
                self.hparams[key] = to_native_python(val)
        else:
            self.output_size = 5
            self.seen_indices = [2, 4, 3]
            self.unseen_indices = [0, 1]
            self.video_list = [3, 5, 4, 2, 1]
            self.fusion_video_scheme = 3

        self._sanitize_hparams()

        self.train_loss = MeanMetric()
        self.train_vis_l1 = MeanMetric()
        self.train_vis_pred_l1 = MeanMetric()
        self.train_blind_l1 = MeanMetric()
        self.train_tv_loss = MeanMetric()
        self.train_ent_loss = MeanMetric()
        self.train_alpha_smooth = MeanMetric()
        self.train_alpha_mean = MeanMetric()

        self.val_metrics = self._build_eval_metrics()
        self.test_metrics = self._build_eval_metrics()

    def build_eval_contract(self) -> Dict[str, Any]:
        """Collect all inference-affecting model and data hyperparameters as native Python types."""
        contract: Dict[str, Any] = {
            "split_protocol": str(self.hparams.split_protocol),
            "window_len": int(self.hparams.window_len),
            "pad_mode": str(self.hparams.pad_mode),
        }
        if self.net is not None and hasattr(self.net, "get_eval_contract"):
            contract.update(to_native_python(self.net.get_eval_contract()))
        return to_native_python(contract)

    def _sanitize_hparams(self) -> None:
        if hasattr(self, "_hparams") and self._hparams is not None:
            for k, v in list(self._hparams.items()):
                self._hparams[k] = to_native_python(v)
        if hasattr(self, "_hparams_initial") and self._hparams_initial is not None:
            for k, v in list(self._hparams_initial.items()):
                self._hparams_initial[k] = to_native_python(v)

    def _build_eval_metrics(self) -> torch.nn.ModuleDict:
        metrics: Dict[str, Any] = {"loss": MeanMetric()}
        for i in range(self.output_size):
            metrics[f"s{i + 1}_mae"] = MeanAbsoluteError()
        metrics["total_mae"] = MeanAbsoluteError()
        metrics["seen_mae"] = MeanAbsoluteError()
        metrics["blind_u_mae"] = MeanAbsoluteError()
        metrics["alpha_mean"] = MeanMetric()
        metrics["spillover_frac"] = MeanMetric()
        return torch.nn.ModuleDict(metrics)

    def _reset_metrics(self, metrics_dict: torch.nn.ModuleDict) -> None:
        for metric in metrics_dict.values():
            metric.reset()

    def forward(
        self,
        wifi_window: torch.Tensor,
        vis_preds_window: torch.Tensor,
        window_valid_mask: Optional[torch.Tensor] = None,
        window_timestamps: Optional[torch.Tensor] = None,
        prev_wifi_frame: Optional[torch.Tensor] = None,
        prev_vis_preds_frame: Optional[torch.Tensor] = None,
        prev_window_valid_mask: Optional[torch.Tensor] = None,
        prev_window_timestamps: Optional[torch.Tensor] = None,
        has_prev_t: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        assert self.net is not None
        return self.net(
            wifi_window=wifi_window,
            vis_preds_window=vis_preds_window,
            window_valid_mask=window_valid_mask,
            window_timestamps=window_timestamps,
            prev_wifi_frame=prev_wifi_frame,
            prev_vis_preds_frame=prev_vis_preds_frame,
            prev_window_valid_mask=prev_window_valid_mask,
            prev_window_timestamps=prev_window_timestamps,
            has_prev_t=has_prev_t,
        )

    def _compute_loss(
        self, out: Dict[str, torch.Tensor], targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if len(self.seen_indices) > 0:
            vis_l1 = F.l1_loss(out["vis_wifi_preds"], targets[:, self.seen_indices])
            if self.net is not None and bool(getattr(self.net, "visible_residual", False)):
                vis_pred_l1 = F.l1_loss(
                    out["preds"][:, self.seen_indices], targets[:, self.seen_indices]
                )
            else:
                vis_pred_l1 = targets.new_tensor(0.0)
        else:
            vis_l1 = targets.new_tensor(0.0)
            vis_pred_l1 = targets.new_tensor(0.0)

        if len(self.unseen_indices) > 0:
            blind_l1 = F.l1_loss(
                out["preds"][:, self.unseen_indices], targets[:, self.unseen_indices]
            )
        else:
            blind_l1 = targets.new_tensor(0.0)

        tv_loss = out["tv_loss"]
        ent_loss = out["ent_loss"]
        alpha_smooth = out["alpha_smooth_loss"]

        total_loss = (
            float(self.hparams.loss_vis_weight) * (vis_l1 + vis_pred_l1)
            + float(self.hparams.loss_blind_weight) * blind_l1
            + float(self.hparams.lambda_tv) * tv_loss
            + float(self.hparams.lambda_ent) * ent_loss
            + float(self.hparams.lambda_alpha_smooth) * alpha_smooth
        )
        return total_loss, {
            "vis_l1": vis_l1,
            "vis_pred_l1": vis_pred_l1,
            "blind_l1": blind_l1,
            "tv_loss": tv_loss,
            "ent_loss": ent_loss,
            "alpha_smooth_loss": alpha_smooth,
        }

    def model_step(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
        targets = batch["target"].contiguous()
        out = self.forward(
            wifi_window=batch["wifi_window"],
            vis_preds_window=batch["vis_preds_window"],
            window_valid_mask=batch.get("window_valid_mask"),
            window_timestamps=batch.get("window_timestamps"),
            prev_wifi_frame=batch.get("prev_wifi_frame"),
            prev_vis_preds_frame=batch.get("prev_vis_preds_frame"),
            prev_window_valid_mask=batch.get("prev_window_valid_mask"),
            prev_window_timestamps=batch.get("prev_window_timestamps"),
            has_prev_t=batch.get("has_prev_t"),
        )
        loss, parts = self._compute_loss(out, targets)
        return loss, parts, out, targets

    def on_train_start(self) -> None:
        self._reset_metrics(self.val_metrics)

    def on_test_start(self) -> None:
        self._reset_metrics(self.test_metrics)

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss, parts, out, _ = self.model_step(batch)
        bsz = batch["target"].shape[0]
        self.train_loss.update(loss.detach(), weight=bsz)
        self.train_vis_l1.update(parts["vis_l1"].detach(), weight=bsz)
        self.train_vis_pred_l1.update(parts["vis_pred_l1"].detach(), weight=bsz)
        self.train_blind_l1.update(parts["blind_l1"].detach(), weight=bsz)
        self.train_tv_loss.update(parts["tv_loss"].detach(), weight=bsz)
        self.train_ent_loss.update(parts["ent_loss"].detach(), weight=bsz)
        self.train_alpha_smooth.update(parts["alpha_smooth_loss"].detach(), weight=bsz)
        self.train_alpha_mean.update(out["alpha_t"].detach().mean(), weight=bsz)

        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/vis_l1", self.train_vis_l1, on_step=False, on_epoch=True)
        self.log("train/vis_pred_l1", self.train_vis_pred_l1, on_step=False, on_epoch=True)
        self.log("train/blind_l1", self.train_blind_l1, on_step=False, on_epoch=True)
        self.log("train/tv_loss", self.train_tv_loss, on_step=False, on_epoch=True)
        self.log("train/ent_loss", self.train_ent_loss, on_step=False, on_epoch=True)
        self.log("train/alpha_smooth_loss", self.train_alpha_smooth, on_step=False, on_epoch=True)
        self.log("train/alpha_mean", self.train_alpha_mean, on_step=False, on_epoch=True)
        return loss

    def _eval_step(
        self, batch: Dict[str, torch.Tensor], metrics_dict: torch.nn.ModuleDict
    ) -> None:
        loss, _, out, targets = self.model_step(batch)
        preds = out["preds"].detach()
        bsz = targets.shape[0]

        metrics_dict["loss"].update(loss.detach(), weight=bsz)
        for i in range(self.output_size):
            metrics_dict[f"s{i + 1}_mae"].update(preds[:, i], targets[:, i])

        total_preds = preds.sum(dim=1)
        total_targets = targets.sum(dim=1)
        metrics_dict["total_mae"].update(total_preds, total_targets)

        if self.seen_indices:
            seen_preds = preds[:, self.seen_indices].sum(dim=1)
            seen_targets = targets[:, self.seen_indices].sum(dim=1)
        else:
            seen_preds = torch.zeros_like(total_preds)
            seen_targets = torch.zeros_like(total_targets)
        metrics_dict["seen_mae"].update(seen_preds, seen_targets)

        if self.unseen_indices:
            unseen_preds = preds[:, self.unseen_indices].sum(dim=1)
            unseen_targets = targets[:, self.unseen_indices].sum(dim=1)
        else:
            unseen_preds = torch.zeros_like(total_preds)
            unseen_targets = torch.zeros_like(total_targets)
        metrics_dict["blind_u_mae"].update(unseen_preds, unseen_targets)

        metrics_dict["alpha_mean"].update(out["alpha_t"].detach().mean(), weight=bsz)
        metrics_dict["spillover_frac"].update(out["spillover_frac"].detach().mean(), weight=bsz)

    def _log_eval_epoch_end(
        self, prefix: str, metrics_dict: torch.nn.ModuleDict
    ) -> None:
        zone_maes = []
        for i in range(self.output_size):
            val = metrics_dict[f"s{i + 1}_mae"].compute()
            zone_maes.append(val)
            self.log(f"{prefix}/s{i + 1}_mae", val, on_epoch=True)

        sum_mae = sum(zone_maes[1:], zone_maes[0])
        blind_d_mae = (
            sum((zone_maes[u] for u in self.unseen_indices[1:]), zone_maes[self.unseen_indices[0]])
            if self.unseen_indices
            else sum_mae.new_tensor(0.0)
        )
        total_mae = metrics_dict["total_mae"].compute()
        cancel_pct = (1.0 - total_mae / torch.clamp(sum_mae, min=1e-12)) * 100.0

        self.log(f"{prefix}/loss", metrics_dict["loss"].compute(), on_epoch=True, prog_bar=False)
        self.log(f"{prefix}/sum_mae", sum_mae, on_epoch=True, prog_bar=True)
        self.log(f"{prefix}/total_mae", total_mae, on_epoch=True)
        self.log(f"{prefix}/seen_mae", metrics_dict["seen_mae"].compute(), on_epoch=True)
        self.log(f"{prefix}/blind_u_mae", metrics_dict["blind_u_mae"].compute(), on_epoch=True)
        self.log(f"{prefix}/blind_d_mae", blind_d_mae, on_epoch=True, prog_bar=True)
        self.log(f"{prefix}/cancel_pct", cancel_pct, on_epoch=True)
        self.log(f"{prefix}/alpha_mean", metrics_dict["alpha_mean"].compute(), on_epoch=True)
        self.log(f"{prefix}/spillover_frac", metrics_dict["spillover_frac"].compute(), on_epoch=True)

        self._reset_metrics(metrics_dict)

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        self._eval_step(batch, self.val_metrics)

    def on_validation_epoch_end(self) -> None:
        self._log_eval_epoch_end("val", self.val_metrics)

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        self._eval_step(batch, self.test_metrics)

    def on_test_epoch_end(self) -> None:
        self._log_eval_epoch_end("test", self.test_metrics)

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Persist native-Python evaluation contract and ensure weights_only=True safety."""
        for key in ("hyper_parameters", "datamodule_hyper_parameters"):
            if key in checkpoint and checkpoint[key] is not None:
                checkpoint[key] = to_native_python(checkpoint[key])
        checkpoint["r3_eval_contract"] = self.build_eval_contract()

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit" and self.net is not None:
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        params = [p for p in self.parameters() if p.requires_grad]
        if self._optimizer_factory is None:
            optimizer = torch.optim.AdamW(params, lr=1e-2, weight_decay=1e-4)
        else:
            optimizer = self._optimizer_factory(params=params)

        if self._scheduler_factory is not None:
            sched_factory = _sanitize_factory(self._scheduler_factory)
            if (
                isinstance(sched_factory, partial)
                and sched_factory.func is torch.optim.lr_scheduler.SequentialLR
            ):
                child_partials = sched_factory.keywords.get("schedulers", [])
                raw_milestones = sched_factory.keywords.get("milestones", [])
                milestones = [int(m) for m in to_native_python(list(raw_milestones))]
                instantiated_children = [p(optimizer=optimizer) for p in child_partials]
                scheduler = torch.optim.lr_scheduler.SequentialLR(
                    optimizer=optimizer,
                    schedulers=instantiated_children,
                    milestones=milestones,
                )
            else:
                scheduler = sched_factory(optimizer=optimizer)

            lr_scheduler_config: Dict[str, Any] = {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            }
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                lr_scheduler_config["monitor"] = "val/blind_d_mae"
            return {"optimizer": optimizer, "lr_scheduler": lr_scheduler_config}

        return {"optimizer": optimizer}
