import inspect
import os
from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
import rootutils
import torch
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig, open_dict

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


def _is_seed_explicitly_overridden() -> bool:
    """Return True when Hydra CLI task overrides explicitly specify ``seed`` (incl. 0 / null)."""
    try:
        from hydra.core.hydra_config import HydraConfig

        if HydraConfig.initialized():
            task_overrides = list(HydraConfig.get().overrides.task)
            return any(
                ov.startswith("seed=") or ov.startswith("+seed=") or ov.startswith("++seed=")
                for ov in task_overrides
            )
    except Exception:
        return False
    return False


def _read_resume_train_seed(ckpt_path: str) -> Tuple[bool, Optional[int]]:
    """Read ``m02_contract.train_seed`` from ``ckpt_path`` without mutating RNG state."""
    if not os.path.exists(ckpt_path):
        return False, None
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    contract = raw_ckpt.get("m02_contract") if isinstance(raw_ckpt, dict) else None
    if isinstance(contract, dict) and "train_seed" in contract:
        raw_seed = contract["train_seed"]
        return True, (None if raw_seed is None else int(raw_seed))
    return False, None


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Trains the model and optionally evaluates on a testset."""
    ckpt_path_cfg = cfg.get("ckpt_path")
    is_resume = ckpt_path_cfg is not None
    seed_explicit = (not is_resume) or _is_seed_explicitly_overridden()

    effective_seed_raw = cfg.get("seed")
    if is_resume and not seed_explicit:
        found, ckpt_seed = _read_resume_train_seed(str(ckpt_path_cfg))
        if found:
            effective_seed_raw = ckpt_seed
            with open_dict(cfg):
                cfg.seed = ckpt_seed

    effective_seed: Optional[int] = (
        None if effective_seed_raw is None else int(effective_seed_raw)
    )
    if effective_seed is not None:
        L.seed_everything(effective_seed, workers=True)
    else:
        # Clear any stale PL_GLOBAL_SEED so unseeded runs never masquerade as default 42.
        os.environ.pop("PL_GLOBAL_SEED", None)

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    validate_datamodule_model_contract(datamodule, model)

    # Always mark explicit=True so on_load_checkpoint never drifts train_seed away
    # from the effective_seed that was actually applied prior to model construction.
    if hasattr(model, "set_train_seed"):
        model.set_train_seed(effective_seed, explicit=True)

    if hasattr(model, "set_data_contract") and hasattr(datamodule, "hparams"):
        hp = datamodule.hparams
        if hasattr(hp, "wifi_file"):
            from src.data.causal_wifi_datamodule import resolve_inherent_wifi_window_s

            resolved_w = resolve_inherent_wifi_window_s(
                str(hp.wifi_file), getattr(hp, "inherent_wifi_window_s", None)
            )
            dm_k = int(getattr(hp, "causal_window_k", 1))
            drop_opt = getattr(hp, "drop_incomplete_train_prefix", None)
            video_indices = [int(x) for x in getattr(hp, "video_list", [3, 5, 4, 2, 1])]
            model.set_data_contract(
                {
                    "wifi_file": str(hp.wifi_file),
                    "causal_window_k": dm_k,
                    "drop_incomplete_train_prefix": (dm_k > 1) if drop_opt is None else bool(drop_opt),
                    "max_k_ref": int(getattr(hp, "max_k_ref", 30)),
                    "inherent_wifi_window_s": int(resolved_w),
                    "split_protocol": str(getattr(hp, "split_protocol", "legacy_swap")),
                    "fusion_video_scheme": int(getattr(hp, "fusion_video_scheme", 3)),
                    "video_indices": video_indices,
                    "video_list": list(video_indices),
                }
            )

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
        fit_kwargs: Dict[str, Any] = {
            "model": model,
            "datamodule": datamodule,
            "ckpt_path": cfg.get("ckpt_path"),
        }
        if (
            cfg.get("ckpt_path") is not None
            and "weights_only" in inspect.signature(trainer.fit).parameters
        ):
            # Trusted local Lightning checkpoints store Hydra/OmegaConf ListConfig in
            # datamodule_hyper_parameters, which PyTorch 2.6+ rejects under weights_only=True.
            fit_kwargs["weights_only"] = False
        trainer.fit(**fit_kwargs)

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
        test_kwargs: Dict[str, Any] = {
            "model": model,
            "datamodule": datamodule,
            "ckpt_path": ckpt_path,
        }
        if (
            ckpt_path is not None
            and "weights_only" in inspect.signature(trainer.test).parameters
        ):
            # Trusted local Lightning checkpoints store Hydra/OmegaConf ListConfig in
            # datamodule_hyper_parameters, which PyTorch 2.6+ rejects under weights_only=True.
            test_kwargs["weights_only"] = False
        trainer.test(**test_kwargs)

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