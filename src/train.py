from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
import rootutils
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils import (
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
    validate_datamodule_model_contract,
)

log = RankedLogger(__name__, rank_zero_only=True)


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trains the model and optionally evaluates on a testset."""
    raw_seed = cfg.get("seed")
    if raw_seed is not None:
        L.seed_everything(int(raw_seed), workers=True)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)
    effective_seed = int(raw_seed) if raw_seed is not None else None
    if hasattr(model, "set_train_seed"):
        model.set_train_seed(effective_seed)
    else:
        model._train_seed = effective_seed
        model._train_seed_set = True

    validate_datamodule_model_contract(datamodule, model)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"))

    train_metrics = dict(trainer.callback_metrics)

    if cfg.get("test"):
        log.info("Starting testing!")
        if not cfg.get("train"):
            ckpt_path = cfg.get("ckpt_path")
            ckpt_mode = "explicit" if ckpt_path else "current(in-memory)"
        else:
            ckpt_cb = trainer.checkpoint_callback
            best_path = getattr(ckpt_cb, "best_model_path", "") if ckpt_cb is not None else ""
            last_path = getattr(ckpt_cb, "last_model_path", "") if ckpt_cb is not None else ""
            if best_path:
                ckpt_path = best_path
                ckpt_mode = "best"
            elif last_path:
                ckpt_path = last_path
                ckpt_mode = "last"
            else:
                ckpt_path = None
                ckpt_mode = "last(in-memory)"

        log.info(f"Testing checkpoint mode={ckpt_mode}, ckpt_path={ckpt_path}")
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)

    test_metrics = dict(trainer.callback_metrics)
    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    extras(cfg)
    metric_dict, _ = train(cfg)
    return get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))


if __name__ == "__main__":
    main()