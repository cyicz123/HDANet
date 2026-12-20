"""LightningModule wrapper for Route 2 (PB-Distill and controlled baselines).

Key guarantees:
1. Lightning 2.5.4 + 2.6.0 & PyTorch 2.5.1 + 2.10 ``weights_only=True`` safe:
   - Ignores ``net``, ``optimizer``, and ``scheduler`` from ``save_hyperparameters`` so
     ``functools.partial`` / ``ListConfig`` never enter checkpoint metadata.
   - Converts all ``hyper_parameters``, ``datamodule_hyper_parameters``, and ``lr_schedulers``
     containers recursively to native Python types in ``on_save_checkpoint`` and inside
     ``configure_optimizers`` (``SequentialLR`` milestones cast to ``list[int]``).
2. Deterministic RNG: uses an isolated CPU ``torch.Generator`` for leave-one-camera-out
   pseudo-blind camera sampling (never calls ``torch.seed()``).
3. Zero-leakage validation selection: logs ``val/pseudo_blind_mae`` computed strictly on
   visible cameras ``V`` (never reads validation blind labels!).
"""

from __future__ import annotations

from functools import partial
from typing import Any, Dict, List, Optional, Sequence

import hydra
import torch
from lightning import LightningModule
from omegaconf import DictConfig, ListConfig

from src.data.label_budget_datamodule import (
    resolve_zone_split,
    to_native,
    validate_blind_label_frac,
)
from src.models.components.pseudoblind_distill import (
    VALID_METHOD_VARIANTS,
    count_trainable_parameters,
)


def _instantiate_scheduler(scheduler_cfg: Any, optimizer: torch.optim.Optimizer) -> Any:
    """Instantiate optimizer scheduler while sanitizing any OmegaConf ``ListConfig`` milestones."""
    if isinstance(scheduler_cfg, partial):
        if scheduler_cfg.func is torch.optim.lr_scheduler.SequentialLR:
            child_partials = list(scheduler_cfg.keywords.get("schedulers", []))
            raw_milestones = to_native(scheduler_cfg.keywords.get("milestones", []))
            milestones = [int(m) for m in raw_milestones]
            children = [_instantiate_scheduler(p, optimizer) for p in child_partials]
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer=optimizer,
                schedulers=children,
                milestones=milestones,
            )
        kwargs = {k: to_native(v) for k, v in scheduler_cfg.keywords.items()}
        return scheduler_cfg.func(optimizer=optimizer, **kwargs)

    if isinstance(scheduler_cfg, (DictConfig, dict)):
        cfg_native = to_native(scheduler_cfg)
        target = str(cfg_native.get("_target_", ""))
        if target.endswith("SequentialLR"):
            children = [
                _instantiate_scheduler(c, optimizer) for c in cfg_native.get("schedulers", [])
            ]
            milestones = [int(m) for m in cfg_native.get("milestones", [])]
            return torch.optim.lr_scheduler.SequentialLR(
                optimizer=optimizer,
                schedulers=children,
                milestones=milestones,
            )
        return hydra.utils.instantiate(cfg_native, optimizer=optimizer)

    if callable(scheduler_cfg):
        return scheduler_cfg(optimizer=optimizer)

    raise TypeError(f"Unsupported scheduler configuration type: {type(scheduler_cfg).__name__}")


def _instantiate_optimizer(optimizer_cfg: Any, params: Any) -> torch.optim.Optimizer:
    if isinstance(optimizer_cfg, partial):
        kwargs = {k: to_native(v) for k, v in optimizer_cfg.keywords.items()}
        return optimizer_cfg.func(params=params, **kwargs)
    if isinstance(optimizer_cfg, (DictConfig, dict)):
        return hydra.utils.instantiate(to_native(optimizer_cfg), params=params)
    if callable(optimizer_cfg):
        return optimizer_cfg(params=params)
    raise TypeError(f"Unsupported optimizer configuration type: {type(optimizer_cfg).__name__}")


def _sanitize_ckpt_tree(obj: Any) -> Any:
    """Recursively replace OmegaConf containers inside checkpoint metadata with native Python."""
    if isinstance(obj, (DictConfig, ListConfig)):
        return to_native(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_ckpt_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_ckpt_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_sanitize_ckpt_tree(v) for v in obj)
    return obj


class PseudoBlindLitModule(LightningModule):
    """Unified LightningModule for Route 2 PB-Distill and controlled baselines."""

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: Any = None,
        scheduler: Any = None,
        method_variant: str = "pb_distill",
        blind_pair: Sequence[int] = (1, 2),
        visible_zones: Optional[Sequence[int]] = None,
        blind_label_frac: float = 0.10,
        sampling_mode: str = "contiguous_survey",
        split_protocol: str = "contiguous_guard",
        lambda_distill: float = 0.5,
        lambda_blind: float = 1.0,
        lambda_mask_reg: float = 0.05,
        num_pseudo_blind: int = 1,
        pb_seed: int = 42,
        compile: bool = False,
    ) -> None:
        super().__init__()
        if method_variant not in VALID_METHOD_VARIANTS or method_variant == "ratecount_zero_label":
            raise ValueError(
                f"PseudoBlindLitModule requires a neural method_variant, got {method_variant!r}."
            )
        if split_protocol != "contiguous_guard":
            raise ValueError(
                f"Route 2 requires split_protocol='contiguous_guard', got {split_protocol!r}."
            )

        frac = validate_blind_label_frac(blind_label_frac)
        bp_resolved, vis_resolved = resolve_zone_split(blind_pair, visible_zones)
        eff_lambda_distill = 0.0 if method_variant == "pb_no_distill" else float(lambda_distill)
        if num_pseudo_blind < 1 or num_pseudo_blind > len(vis_resolved):
            raise ValueError(
                f"num_pseudo_blind must be in [1, {len(vis_resolved)}], got {num_pseudo_blind}."
            )

        # Cross-check net metadata against module contract.
        if hasattr(net, "blind_pair") and list(net.blind_pair) != bp_resolved:
            raise ValueError(
                f"Contract mismatch: model blind_pair={bp_resolved} != net.blind_pair={list(net.blind_pair)}"
            )
        if hasattr(net, "visible_zones") and list(net.visible_zones) != vis_resolved:
            raise ValueError(
                f"Contract mismatch: model visible_zones={vis_resolved} != net.visible_zones={list(net.visible_zones)}"
            )
        if hasattr(net, "blind_label_frac") and abs(float(net.blind_label_frac) - frac) > 1e-9:
            raise ValueError(
                f"Contract mismatch: model blind_label_frac={frac} != net.blind_label_frac={net.blind_label_frac}"
            )
        if hasattr(net, "method_variant") and str(net.method_variant) != str(method_variant):
            raise ValueError(
                f"Contract mismatch: model method_variant={method_variant!r} != net.method_variant={net.method_variant!r}"
            )

        # Save strictly native Python primitives (ignore net/optimizer/scheduler for weights_only=True).
        self.save_hyperparameters(logger=False, ignore=["net", "optimizer", "scheduler"])
        clean_hparams = {
            "method_variant": str(method_variant),
            "blind_pair": bp_resolved,
            "visible_zones": vis_resolved,
            "blind_label_frac": float(frac),
            "sampling_mode": str(sampling_mode),
            "split_protocol": str(split_protocol),
            "lambda_distill": eff_lambda_distill,
            "lambda_blind": float(lambda_blind),
            "lambda_mask_reg": float(lambda_mask_reg),
            "num_pseudo_blind": int(num_pseudo_blind),
            "pb_seed": int(pb_seed),
            "compile": bool(compile),
            "trainable_params": count_trainable_parameters(net),
        }
        self.hparams.clear()
        self.hparams.update(clean_hparams)
        self._hparams_initial = to_native(clean_hparams)

        self.net = net
        self._optimizer_cfg = optimizer
        self._scheduler_cfg = scheduler

        self.blind_pair: List[int] = bp_resolved
        self.visible_zones: List[int] = vis_resolved
        self.blind_indices: List[int] = [z - 1 for z in bp_resolved]
        self.visible_indices: List[int] = [z - 1 for z in vis_resolved]
        self.blind_label_frac: float = float(frac)
        self.method_variant: str = str(method_variant)
        self.sampling_mode: str = str(sampling_mode)
        self.split_protocol: str = str(split_protocol)

        # Isolated deterministic CPU generator for pseudo-blind camera selection (never torch.seed()).
        self._pb_rng = torch.Generator(device="cpu")
        self._pb_rng.manual_seed(int(pb_seed))

        # Test accumulators for exact epoch-level metrics (S, T, U, D, Cancel%, per-zone).
        self._test_preds: List[torch.Tensor] = []
        self._test_targets: List[torch.Tensor] = []
        self._val_pb_errs: List[torch.Tensor] = []

    def forward(self, x: Any) -> torch.Tensor:
        return self.net(x)

    def _sample_pseudo_blind_slots(self) -> List[int]:
        n_vis = len(self.visible_zones)
        k = int(self.hparams["num_pseudo_blind"])
        if k >= n_vis:
            return list(range(n_vis))
        perm = torch.randperm(n_vis, generator=self._pb_rng)[:k]
        return [int(i) for i in perm.tolist()]

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        slots = self._sample_pseudo_blind_slots()
        out = self.net.compute_training_losses(
            wifi=batch["wifi"],
            video=batch["video"],
            visible_targets=batch["visible_targets"],
            blind_targets=batch["blind_targets"],
            blind_label_mask=batch["blind_label_mask"],
            pseudo_blind_slots=slots,
            lambda_distill=float(self.hparams["lambda_distill"]),
            lambda_blind=float(self.hparams["lambda_blind"]),
            lambda_mask_reg=float(self.hparams["lambda_mask_reg"]),
        )
        loss = out["loss"]
        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=batch["wifi"].shape[0])
        self.log("train/loss_pb_cnt", out["loss_pb_cnt"], on_step=False, on_epoch=True, batch_size=batch["wifi"].shape[0])
        self.log("train/loss_distill", out["loss_distill"], on_step=False, on_epoch=True, batch_size=batch["wifi"].shape[0])
        self.log("train/loss_blind", out["loss_blind"], on_step=False, on_epoch=True, batch_size=batch["wifi"].shape[0])
        self.log("train/loss_mask_reg", out["loss_mask_reg"], on_step=False, on_epoch=True, batch_size=batch["wifi"].shape[0])
        return loss

    def on_validation_epoch_start(self) -> None:
        self._val_pb_errs.clear()

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        # Zero-leakage validation: strictly visible cameras & visible labels only!
        val_pb_mae = self.net.compute_val_pseudo_blind_mae(
            wifi=batch["wifi"],
            video=batch["video"],
            visible_targets=batch["visible_targets"],
        )
        bsz = int(batch["wifi"].shape[0])
        self._val_pb_errs.append(val_pb_mae.detach().reshape(1) * bsz)
        self.log("val/pseudo_blind_mae", val_pb_mae, on_step=False, on_epoch=True, prog_bar=True, batch_size=bsz)

    def on_test_epoch_start(self) -> None:
        self._test_preds.clear()
        self._test_targets.clear()

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        inf = self.net.forward_inference(batch["wifi"], batch["video"])
        preds = inf["preds"].detach().cpu()
        bsz = preds.shape[0]
        targets = preds.new_zeros((bsz, 5))
        vis_t = batch["visible_targets"].detach().cpu()
        blind_t = batch["blind_targets"].detach().cpu()
        for slot, z in enumerate(self.visible_zones):
            targets[:, z - 1] = vis_t[:, slot]
        for slot, u in enumerate(self.blind_pair):
            targets[:, u - 1] = blind_t[:, slot]
        self._test_preds.append(preds)
        self._test_targets.append(targets)

    def on_test_epoch_end(self) -> None:
        if not self._test_preds:
            return
        preds = torch.cat(self._test_preds, dim=0).to(torch.float64)
        targets = torch.cat(self._test_targets, dim=0).to(torch.float64)

        per_zone_mae = [float(torch.abs(preds[:, i] - targets[:, i]).mean().item()) for i in range(5)]
        for i, v in enumerate(per_zone_mae):
            self.log(f"test/s{i + 1}_mae", v, prog_bar=False)

        sum_zone_mae = float(sum(per_zone_mae))
        total_mae = float(torch.abs(preds.sum(dim=1) - targets.sum(dim=1)).mean().item())
        blind_u_mae = float(
            torch.abs(
                preds[:, self.blind_indices].sum(dim=1) - targets[:, self.blind_indices].sum(dim=1)
            ).mean().item()
        )
        blind_d_mae = float(sum(per_zone_mae[i] for i in self.blind_indices))
        cancel_pct = float(100.0 * (1.0 - total_mae / max(sum_zone_mae, 1e-12)))

        self.log("test/U", blind_u_mae, prog_bar=True)
        self.log("test/D", blind_d_mae, prog_bar=False)
        self.log("test/S", sum_zone_mae, prog_bar=True)
        self.log("test/T", total_mae, prog_bar=True)
        self.log("test/cancel_pct", cancel_pct, prog_bar=False)

        self._test_preds.clear()
        self._test_targets.clear()

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Ensure zero OmegaConf containers enter saved checkpoints (weights_only=True safe)."""
        for key in ("hyper_parameters", "datamodule_hyper_parameters", "lr_schedulers"):
            if key in checkpoint:
                checkpoint[key] = _sanitize_ckpt_tree(checkpoint[key])
        checkpoint["pb_rng_state"] = self._pb_rng.get_state()

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        rng_state = checkpoint.get("pb_rng_state")
        if isinstance(rng_state, torch.Tensor):
            self._pb_rng.set_state(rng_state.to(torch.uint8).cpu())

    def setup(self, stage: str) -> None:
        if bool(self.hparams["compile"]) and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        if self._optimizer_cfg is None:
            optimizer = torch.optim.Adam(
                [p for p in self.net.parameters() if p.requires_grad], lr=1e-3
            )
        else:
            trainable = [p for p in self.net.parameters() if p.requires_grad]
            optimizer = _instantiate_optimizer(self._optimizer_cfg, trainable)

        if self._scheduler_cfg is None:
            return {"optimizer": optimizer}

        scheduler = _instantiate_scheduler(self._scheduler_cfg, optimizer)
        lr_cfg: Dict[str, Any] = {
            "scheduler": scheduler,
            "interval": "epoch",
            "frequency": 1,
        }
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            lr_cfg["monitor"] = "val/pseudo_blind_mae"
        return {"optimizer": optimizer, "lr_scheduler": lr_cfg}
