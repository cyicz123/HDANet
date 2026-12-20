import os
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import torch
from lightning import LightningModule
from torchmetrics import MeanAbsoluteError, MeanSquaredError, Metric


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


def verify_data_contract_match(
    expected: Dict[str, Any],
    actual: Dict[str, Any],
    context: str = "",
) -> None:
    """Strictly verify resume/checkpoint data contracts match across protocol, WiFi, and camera order."""
    prefix = f"{context}: " if context else ""
    mismatches: List[str] = []

    if "split_protocol" in expected and "split_protocol" in actual:
        if str(expected["split_protocol"]) != str(actual["split_protocol"]):
            mismatches.append(
                f"split_protocol (ckpt={expected['split_protocol']!r}, current={actual['split_protocol']!r})"
            )

    if "wifi_file" in expected and "wifi_file" in actual:
        exp_wf = os.path.basename(str(expected["wifi_file"]))
        act_wf = os.path.basename(str(actual["wifi_file"]))
        if exp_wf != act_wf:
            mismatches.append(f"wifi_file (ckpt={exp_wf!r}, current={act_wf!r})")

    for key in ("causal_window_k", "inherent_wifi_window_s", "fusion_video_scheme"):
        if key in expected and key in actual:
            if int(expected[key]) != int(actual[key]):
                mismatches.append(
                    f"{key} (ckpt={int(expected[key])!r}, current={int(actual[key])!r})"
                )

    exp_vidx = expected.get("video_indices", expected.get("video_list"))
    act_vidx = actual.get("video_indices", actual.get("video_list"))
    if exp_vidx is not None and act_vidx is not None:
        exp_list = [int(x) for x in exp_vidx]
        act_list = [int(x) for x in act_vidx]
        if exp_list != act_list:
            mismatches.append(f"video_indices (ckpt={exp_list!r}, current={act_list!r})")

    if mismatches:
        raise ValueError(
            f"{prefix}data contract mismatch: " + "; ".join(mismatches)
        )


class FusionLitModule(LightningModule):
    """LightningModule for multi-modal WiFi + video 5-zone crowd counting."""

    def __init__(
        self,
        net: Optional[torch.nn.Module],
        optimizer: Any,
        scheduler: Any,
        compile: bool,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False, ignore=["net"])

        self.net = net
        self.criterion = torch.nn.MSELoss()
        self._train_seed: Optional[int] = None
        self._train_seed_explicit: bool = False
        self._data_contract: Optional[Dict[str, Any]] = None

        self.train_mae = MeanAbsoluteError()
        self.train_mse = MeanSquaredError()
        self.train_loss = MeanSquaredError()
        self.val_loss = MeanSquaredError()
        self.test_loss = MeanSquaredError()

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

    def set_train_seed(self, seed: Optional[int], explicit: bool = True) -> None:
        """Record the active training seed for checkpoint persistence (respecting resume overrides)."""
        self._train_seed = None if seed is None else int(seed)
        self._train_seed_explicit = bool(explicit)

    def set_data_contract(self, data_contract: Optional[Dict[str, Any]]) -> None:
        """Record pure-primitive data contract metadata for checkpoint persistence."""
        if data_contract is None:
            self._data_contract = None
            return
        normalized = dict(data_contract)
        vidx = normalized.get("video_indices", normalized.get("video_list"))
        if vidx is not None:
            vidx_list = [int(x) for x in vidx]
            normalized["video_indices"] = vidx_list
            normalized["video_list"] = list(vidx_list)
        self._data_contract = normalized

    def build_m02_contract(self) -> Dict[str, Any]:
        """Build pure-primitive ``m02_contract`` dictionary (``weights_only=True`` safe)."""
        contract: Dict[str, Any] = {"train_seed": self._train_seed}
        if self.net is not None and hasattr(self.net, "causal_kernel"):
            k_contract = dict(self.net.export_kernel_contract())
            k_contract["freeze_kernel"] = bool(getattr(self.net, "_freeze_kernel", True))
            contract["kernel"] = k_contract
        if self._data_contract is not None:
            contract["data"] = dict(self._data_contract)
        return contract

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        checkpoint["m02_contract"] = self.build_m02_contract()

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        contract = checkpoint.get("m02_contract")
        if not isinstance(contract, dict):
            return
        if "kernel" in contract and isinstance(contract["kernel"], dict):
            if self.net is not None and hasattr(self.net, "causal_kernel"):
                from src.models.components.causal_temporal_kernel import (
                    verify_kernel_contract_match,
                )

                verify_kernel_contract_match(
                    contract["kernel"],
                    self.net.export_kernel_contract(),
                    context="Lightning checkpoint m02_contract",
                )
        if "train_seed" in contract and not self._train_seed_explicit:
            raw_seed = contract["train_seed"]
            self._train_seed = None if raw_seed is None else int(raw_seed)
        if "data" in contract and isinstance(contract["data"], dict):
            if self._data_contract is not None:
                verify_data_contract_match(
                    contract["data"],
                    self._data_contract,
                    context="Lightning checkpoint m02_contract",
                )
            else:
                self.set_data_contract(contract["data"])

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

    def model_step(
        self, batch: Tuple[Any, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x, y = batch
        targets = y.contiguous()
        preds = self.forward(x).contiguous()
        loss = self.criterion(preds, targets)
        return loss, preds, targets

    def training_step(self, batch: Tuple[Any, Any], batch_idx: int) -> torch.Tensor:
        loss, preds, targets = self.model_step(batch)

        self.train_loss(preds, targets)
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
        _, preds, targets = self.model_step(batch)

        loss_metric.update(preds, targets)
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