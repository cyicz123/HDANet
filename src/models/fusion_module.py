from functools import partial
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torchmetrics import MeanAbsoluteError, MeanMetric, MeanSquaredError, Metric

VALID_LOSS_TYPES = ("mse", "zone_l1_total")
_UNSET_SEED = object()


class SumZoneMAE(Metric):
    """Exact epoch-level sum of per-zone MAEs: sum_i mean_t |e_{t,i}|."""

    full_state_update = False

    def __init__(self, num_cameras: int) -> None:
        super().__init__()
        self.add_state(
            "sum_abs_zone",
            default=torch.zeros(num_cameras, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "count",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        diff = torch.abs(preds.to(torch.float64) - targets.to(torch.float64))
        self.sum_abs_zone += torch.sum(diff, dim=0)
        self.count += preds.shape[0]

    def compute(self) -> torch.Tensor:
        denom = torch.clamp(self.count, min=1).to(torch.float64)
        return torch.sum(self.sum_abs_zone / denom)


class CancelRatio(Metric):
    """Exact epoch-level error cancellation ratio: (sum_zone_mae - total_mae) / max(sum_zone_mae, 1e-8)."""

    full_state_update = False

    def __init__(self, num_cameras: int) -> None:
        super().__init__()
        self.add_state(
            "sum_abs_zone",
            default=torch.zeros(num_cameras, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "sum_abs_total",
            default=torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "count",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        diff = preds.to(torch.float64) - targets.to(torch.float64)
        self.sum_abs_zone += torch.sum(torch.abs(diff), dim=0)
        self.sum_abs_total += torch.sum(torch.abs(torch.sum(diff, dim=1)))
        self.count += preds.shape[0]

    def compute(self) -> torch.Tensor:
        denom = torch.clamp(self.count, min=1).to(torch.float64)
        sum_zone_mae = torch.sum(self.sum_abs_zone / denom)
        total_mae = self.sum_abs_total / denom
        return (sum_zone_mae - total_mae) / torch.clamp(sum_zone_mae, min=1e-8)


class CrowdTotalMAPE(Metric):
    """Epoch-level total count MAPE (%) or accuracy (100 - MAPE) with clamped denominator."""

    full_state_update = False

    def __init__(self, as_accuracy: bool = False) -> None:
        super().__init__()
        self.as_accuracy = as_accuracy
        self.add_state(
            "sum_ape",
            default=torch.tensor(0.0, dtype=torch.float64),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "total",
            default=torch.tensor(0, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        denom = torch.clamp(targets.to(torch.float64), min=1e-6)
        ape = torch.abs(preds.to(torch.float64) - targets.to(torch.float64)) / denom
        self.sum_ape += torch.sum(ape)
        self.total += targets.numel()

    def compute(self) -> torch.Tensor:
        mape = (self.sum_ape / torch.clamp(self.total, min=1)) * 100.0
        if self.as_accuracy:
            return 100.0 - mape
        return mape


class FusionLitModule(LightningModule):
    """LightningModule for multi-modal WiFi + video 5-zone crowd counting."""

    def __init__(
        self,
        net: Optional[torch.nn.Module],
        optimizer: Any,
        scheduler: Any,
        compile: bool,
        loss_type: str = "mse",
        lambda_total: float = 0.2,
        train_seed: Any = _UNSET_SEED,
    ) -> None:
        super().__init__()
        if loss_type not in VALID_LOSS_TYPES:
            raise ValueError(
                f"Invalid loss_type {loss_type!r}. Expected one of {VALID_LOSS_TYPES}."
            )
        self.save_hyperparameters(logger=False, ignore=["net", "train_seed"])

        self._train_seed: Optional[int] = None
        self._train_seed_set: bool = False
        if train_seed is not _UNSET_SEED:
            self.set_train_seed(train_seed)

        self.net = net
        self.loss_type = loss_type
        self.lambda_total = float(lambda_total)
        self.criterion = torch.nn.MSELoss()

        self.train_mae = MeanAbsoluteError()
        self.train_mse = MeanSquaredError()
        if self.loss_type == "mse":
            self.train_loss: Metric = MeanSquaredError()
            self.val_loss: Metric = MeanSquaredError()
            self.test_loss: Metric = MeanSquaredError()
        else:
            self.train_loss = MeanMetric()
            self.val_loss = MeanMetric()
            self.test_loss = MeanMetric()

        self.is_multicam = hasattr(self.net, "video_list")
        if self.is_multicam:
            self.video_list = list(self.net.video_list)
            self.fusion_video_scheme = int(
                getattr(self.net, "fusion_video_scheme", len(self.video_list))
            )
            self.num_cameras = int(self.net.output_size)
            self.input_cameras = list(self.video_list[: self.fusion_video_scheme])
            self.seen_indices = [
                cam_id - 1 for cam_id in self.input_cameras if 1 <= cam_id <= self.num_cameras
            ]
            self.unseen_indices = [
                idx for idx in range(self.num_cameras) if idx not in self.seen_indices
            ]

            self.val_metrics = self._build_eval_metrics()
            self.test_metrics = self._build_eval_metrics()
        else:
            self.val_mae = MeanAbsoluteError()
            self.val_mse = MeanSquaredError()
            self.test_mae = MeanAbsoluteError()
            self.test_mse = MeanSquaredError()

    def _build_eval_metrics(self) -> torch.nn.ModuleDict:
        metrics: Dict[str, Metric] = {}
        for i in range(self.num_cameras):
            metrics[f"s{i + 1}_mae"] = MeanAbsoluteError()
            metrics[f"s{i + 1}_mse"] = MeanSquaredError()
        metrics["total_mae"] = MeanAbsoluteError()
        metrics["total_mse"] = MeanSquaredError()
        metrics["total_mape"] = CrowdTotalMAPE(as_accuracy=False)
        metrics["total_acc"] = CrowdTotalMAPE(as_accuracy=True)
        metrics["sum_zone_mae"] = SumZoneMAE(num_cameras=self.num_cameras)
        metrics["cancel_ratio"] = CancelRatio(num_cameras=self.num_cameras)
        metrics["seen_mae"] = MeanAbsoluteError()
        if len(self.unseen_indices) > 0:
            metrics["unseen_mae"] = MeanAbsoluteError()
        return torch.nn.ModuleDict(metrics)

    def _reset_eval_metrics(
        self,
        loss_metric: Metric,
        metrics_dict: Optional[torch.nn.ModuleDict],
        single_mae: Optional[Metric],
        single_mse: Optional[Metric],
    ) -> None:
        loss_metric.reset()
        if self.is_multicam and metrics_dict is not None:
            for metric in metrics_dict.values():
                metric.reset()
        elif single_mae is not None and single_mse is not None:
            single_mae.reset()
            single_mse.reset()

    def set_train_seed(self, seed: Optional[int]) -> None:
        """Record the effective run seed (including explicit None) for checkpoint provenance."""
        self._train_seed = int(seed) if seed is not None else None
        self._train_seed_set = True

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        if getattr(self, "_train_seed_set", False):
            checkpoint["seed"] = self._train_seed

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        if not getattr(self, "_train_seed_set", False) and "seed" in checkpoint:
            raw_seed = checkpoint["seed"]
            self._train_seed = int(raw_seed) if raw_seed is not None else None
            self._train_seed_set = True

    def forward(self, x: Any) -> torch.Tensor:
        return self.net(x)

    def on_train_start(self) -> None:
        self._reset_eval_metrics(
            self.val_loss,
            getattr(self, "val_metrics", None),
            getattr(self, "val_mae", None),
            getattr(self, "val_mse", None),
        )

    def on_test_start(self) -> None:
        self._reset_eval_metrics(
            self.test_loss,
            getattr(self, "test_metrics", None),
            getattr(self, "test_mae", None),
            getattr(self, "test_mse", None),
        )

    def _compute_loss(self, preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "mse":
            return self.criterion(preds, targets)
        return F.l1_loss(preds, targets) + self.lambda_total * F.l1_loss(
            preds.sum(dim=1), targets.sum(dim=1)
        )

    def _update_loss_metric(
        self,
        loss_metric: Metric,
        loss: torch.Tensor,
        preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> None:
        if self.loss_type == "mse":
            loss_metric.update(preds, targets)
        else:
            loss_metric.update(loss.detach(), weight=targets.shape[0])

    def model_step(
        self, batch: Tuple[Any, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y = batch
        targets = y.contiguous()
        preds = self.forward(x).contiguous()
        loss = self._compute_loss(preds, targets)
        return loss, preds, targets

    def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> torch.Tensor:
        loss, preds, targets = self.model_step(batch)

        self._update_loss_metric(self.train_loss, loss, preds, targets)
        self.train_mae(preds, targets)
        self.train_mse(preds, targets)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/mae", self.train_mae, on_step=False, on_epoch=True, prog_bar=True)
        self.log("train/mse", self.train_mse, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def _eval_step(
        self,
        batch: Tuple[Any, Any],
        prefix: str,
        loss_metric: Metric,
        metrics_dict: Optional[torch.nn.ModuleDict],
        single_mae: Optional[Metric],
        single_mse: Optional[Metric],
    ) -> None:
        loss, preds, targets = self.model_step(batch)

        self._update_loss_metric(loss_metric, loss, preds, targets)
        self.log(f"{prefix}/loss", loss_metric, on_step=False, on_epoch=True, prog_bar=True)

        if self.is_multicam and metrics_dict is not None:
            for i in range(self.num_cameras):
                metrics_dict[f"s{i + 1}_mae"].update(preds[:, i], targets[:, i])
                metrics_dict[f"s{i + 1}_mse"].update(preds[:, i], targets[:, i])

            total_preds = torch.sum(preds, dim=1)
            total_targets = torch.sum(targets, dim=1)
            metrics_dict["total_mae"].update(total_preds, total_targets)
            metrics_dict["total_mse"].update(total_preds, total_targets)
            metrics_dict["total_mape"].update(total_preds, total_targets)
            metrics_dict["total_acc"].update(total_preds, total_targets)
            metrics_dict["sum_zone_mae"].update(preds, targets)
            metrics_dict["cancel_ratio"].update(preds, targets)

            if self.seen_indices:
                seen_preds = torch.sum(preds[:, self.seen_indices], dim=1)
                seen_targets = torch.sum(targets[:, self.seen_indices], dim=1)
            else:
                seen_preds = torch.zeros_like(total_preds)
                seen_targets = torch.zeros_like(total_targets)
            metrics_dict["seen_mae"].update(seen_preds, seen_targets)

            if len(self.unseen_indices) > 0:
                unseen_preds = torch.sum(preds[:, self.unseen_indices], dim=1)
                unseen_targets = torch.sum(targets[:, self.unseen_indices], dim=1)
                metrics_dict["unseen_mae"].update(unseen_preds, unseen_targets)

            for key, metric in metrics_dict.items():
                self.log(
                    f"{prefix}/{key}",
                    metric,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=(key == "total_mae"),
                )
        elif single_mae is not None and single_mse is not None:
            single_mae.update(preds, targets)
            single_mse.update(preds, targets)
            self.log(f"{prefix}/mae", single_mae, on_step=False, on_epoch=True, prog_bar=True)
            self.log(f"{prefix}/mse", single_mse, on_step=False, on_epoch=True, prog_bar=True)

    def validation_step(self, batch: Tuple[Any, Any], batch_idx: int) -> None:
        self._eval_step(
            batch=batch,
            prefix="val",
            loss_metric=self.val_loss,
            metrics_dict=getattr(self, "val_metrics", None),
            single_mae=getattr(self, "val_mae", None),
            single_mse=getattr(self, "val_mse", None),
        )

    def test_step(self, batch: Tuple[Any, Any], batch_idx: int) -> None:
        self._eval_step(
            batch=batch,
            prefix="test",
            loss_metric=self.test_loss,
            metrics_dict=getattr(self, "test_metrics", None),
            single_mae=getattr(self, "test_mae", None),
            single_mse=getattr(self, "test_mse", None),
        )

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler_partial = self.hparams.scheduler

            if (
                isinstance(scheduler_partial, partial)
                and scheduler_partial.func is torch.optim.lr_scheduler.SequentialLR
            ):
                child_partials = scheduler_partial.keywords.get("schedulers", [])
                milestones = scheduler_partial.keywords.get("milestones", [])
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
                lr_scheduler_config["monitor"] = "val/loss"

            return {
                "optimizer": optimizer,
                "lr_scheduler": lr_scheduler_config,
            }

        return {"optimizer": optimizer}


if __name__ == "__main__":
    _ = FusionLitModule(None, None, None, False)