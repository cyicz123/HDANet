import warnings
from importlib.util import find_spec
from typing import Any, Callable, Dict, Optional, Tuple

from omegaconf import DictConfig

from src.utils import pylogger, rich_utils

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


def extras(cfg: DictConfig) -> None:
    """Applies optional utilities before the task is started."""
    if not cfg.get("extras"):
        log.warning("Extras config not found! <cfg.extras=null>")
        return

    if cfg.extras.get("ignore_warnings"):
        log.info("Disabling python warnings! <cfg.extras.ignore_warnings=True>")
        warnings.filterwarnings("ignore")

    if cfg.extras.get("enforce_tags"):
        log.info("Enforcing tags! <cfg.extras.enforce_tags=True>")
        rich_utils.enforce_tags(cfg, save_to_file=True)

    if cfg.extras.get("print_config"):
        log.info("Printing config tree with Rich! <cfg.extras.print_config=True>")
        rich_utils.print_config_tree(cfg, resolve=True, save_to_file=True)


def validate_datamodule_model_contract(datamodule: Any, model: Any) -> None:
    """Verify fusion_video_scheme, video_list, and 5-zone output_size alignment."""
    dm_hparams = getattr(datamodule, "hparams", None)
    net = getattr(model, "net", None)
    if dm_hparams is None or net is None:
        return
    if not hasattr(dm_hparams, "fusion_video_scheme") or not hasattr(net, "fusion_video_scheme"):
        return

    data_scheme = int(dm_hparams.fusion_video_scheme)
    model_scheme = int(net.fusion_video_scheme)
    if data_scheme != model_scheme:
        raise ValueError(
            f"Data/model contract mismatch: data.fusion_video_scheme ({data_scheme}) != "
            f"model.net.fusion_video_scheme ({model_scheme})"
        )

    data_video_list = list(dm_hparams.video_list)
    model_video_list = list(net.video_list)
    if data_video_list != model_video_list:
        raise ValueError(
            f"Data/model contract mismatch: list(data.video_list) ({data_video_list}) != "
            f"list(model.net.video_list) ({model_video_list})"
        )

    output_size = int(getattr(net, "output_size", -1))
    if output_size != 5:
        raise ValueError(
            f"Data/model contract mismatch: expected model.net.output_size == 5, got {output_size}"
        )


def task_wrapper(task_func: Callable) -> Callable:
    """Optional decorator that controls the failure behavior when executing the task function."""

    def wrap(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        try:
            metric_dict, object_dict = task_func(cfg=cfg)
        except Exception as ex:
            log.exception("")
            raise ex
        finally:
            log.info(f"Output dir: {cfg.paths.output_dir}")
            if find_spec("wandb"):
                import wandb

                if wandb.run:
                    log.info("Closing wandb!")
                    wandb.finish()

        return metric_dict, object_dict

    return wrap


def get_metric_value(metric_dict: Dict[str, Any], metric_name: Optional[str]) -> Optional[float]:
    """Safely retrieves value of the metric logged in LightningModule."""
    if not metric_name:
        log.info("Metric name is None! Skipping metric value retrieval...")
        return None

    if metric_name not in metric_dict:
        raise Exception(
            f"Metric value not found! <metric_name={metric_name}>\n"
            "Make sure metric name logged in LightningModule is correct!\n"
            "Make sure `optimized_metric` name in `hparams_search` config is correct!"
        )

    metric_value = metric_dict[metric_name].item()
    log.info(f"Retrieved metric value! <{metric_name}={metric_value}>")
    return metric_value