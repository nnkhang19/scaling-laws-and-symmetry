from typing import Any, Dict
import logging

import hydra
from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import OmegaConf

log = logging.getLogger(__name__)


@rank_zero_only
def log_hyperparameters(object_dict: Dict[str, Any]) -> None:
    """Selectively log hyperparameters and parameter counts.

    Expects ``{"cfg", "model", "trainer"}`` keys in ``object_dict``.
    Skips gracefully when no logger is attached (e.g., local debugging).
    """

    cfg = OmegaConf.to_container(object_dict["cfg"])
    model = object_dict["model"]
    trainer = object_dict["trainer"]

    if not trainer.logger:
        log.warning("Logger not found; skipping hyperparameter logging.")
        return

    hparams = {
        "data": cfg.get("data"),
        "trainer": cfg.get("trainer"),
        "callbacks": cfg.get("callbacks"),
        "task_name": cfg.get("task_name"),
        "ckpt_path": cfg.get("ckpt_path"),
        "seed": cfg.get("seed"),
        "force_field_module": cfg.get("force_field_module"),
    }

    hparams.update(
        {
            "model/params/total": sum(p.numel() for p in model.parameters()),
            "model/params/trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "model/params/non_trainable": sum(p.numel() for p in model.parameters() if not p.requires_grad),
            "output_dir": hydra.core.hydra_config.HydraConfig.get()["runtime"].get("output_dir"),
        }
    )

    for logger in trainer.loggers:
        logger.log_hyperparams(hparams)
        # common lightweight scalar for dashboards
        if hasattr(logger, "log"):
            logger.log({"num_params": hparams["model/params/trainable"]})
