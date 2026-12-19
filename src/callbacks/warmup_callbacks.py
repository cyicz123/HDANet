from typing import Any, Dict

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint


def _resolve_effective_min_epoch(trainer: Any, min_epoch: int) -> int:
    """Unlock warmup guard automatically when max_epochs <= min_epoch (e.g. smoke tests)."""
    max_epochs = getattr(trainer, "max_epochs", None)
    if max_epochs is not None and 0 < max_epochs <= min_epoch:
        return 0
    return min_epoch


class WarmupModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that skips top-k updates before ``min_epoch`` while always saving ``last.ckpt``."""

    def __init__(self, *args: Any, min_epoch: int = 20, **kwargs: Any) -> None:
        self.min_epoch = int(min_epoch)
        self._last_ckpt_saved_step: int = -1
        super().__init__(*args, **kwargs)

    def _save_topk_checkpoint(
        self, trainer: "pl.Trainer", monitor_candidates: Dict[str, torch.Tensor]
    ) -> None:
        if trainer.current_epoch < _resolve_effective_min_epoch(trainer, self.min_epoch):
            return
        super()._save_topk_checkpoint(trainer, monitor_candidates)

    def _save_last_checkpoint(
        self, trainer: "pl.Trainer", monitor_candidates: Dict[str, torch.Tensor]
    ) -> None:
        """Always persist the latest epoch/step to last.ckpt independent of top-k selection."""
        if not self.save_last or trainer.sanity_checking:
            return

        filepath = self.format_checkpoint_name(monitor_candidates, self.CHECKPOINT_NAME_LAST)

        if self._enable_version_counter:
            version_cnt = self.STARTING_VERSION
            while self.file_exists(filepath, trainer) and filepath != self.last_model_path:
                filepath = self.format_checkpoint_name(
                    monitor_candidates, self.CHECKPOINT_NAME_LAST, ver=version_cnt
                )
                version_cnt += 1

        previous, self.last_model_path = self.last_model_path, filepath
        self._save_checkpoint(trainer, filepath)
        self._last_ckpt_saved_step = trainer.global_step
        if previous and self._should_remove_checkpoint(trainer, previous, filepath):
            self._remove_checkpoint(trainer, previous)

    def _ensure_last_checkpoint(self, trainer: "pl.Trainer", skip_saving: bool) -> None:
        """Guarantee last.ckpt is saved once per step across Lightning 2.5 and 2.6."""
        if (
            skip_saving
            or not self.save_last
            or trainer.sanity_checking
            or self._last_ckpt_saved_step == trainer.global_step
        ):
            return
        self._save_last_checkpoint(trainer, self._monitor_candidates(trainer))

    def on_train_epoch_end(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"
    ) -> None:
        skip_saving = self._should_skip_saving_checkpoint(trainer)
        save_on_train = self._should_save_on_train_epoch_end(trainer)
        super().on_train_epoch_end(trainer, pl_module)
        if save_on_train:
            self._ensure_last_checkpoint(trainer, skip_saving)

    def on_validation_end(
        self, trainer: "pl.Trainer", pl_module: "pl.LightningModule"
    ) -> None:
        skip_saving = self._should_skip_saving_checkpoint(trainer)
        save_on_val = not self._should_save_on_train_epoch_end(trainer)
        super().on_validation_end(trainer, pl_module)
        if save_on_val:
            self._ensure_last_checkpoint(trainer, skip_saving)


class WarmupEarlyStopping(EarlyStopping):
    """EarlyStopping that ignores wait_count and stopping checks before ``min_epoch``."""

    def __init__(self, *args: Any, min_epoch: int = 20, **kwargs: Any) -> None:
        self.min_epoch = int(min_epoch)
        super().__init__(*args, **kwargs)

    def _run_early_stopping_check(self, trainer: "pl.Trainer") -> None:
        if trainer.current_epoch < _resolve_effective_min_epoch(trainer, self.min_epoch):
            return
        super()._run_early_stopping_check(trainer)
