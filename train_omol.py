import os
import logging

import hydra
import torch
import lightning as L
from lightning import LightningDataModule, LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import OmegaConf

import humanize
import rootutils
from utils.log import log_hyperparameters

log = logging.getLogger(__name__)

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


def default_checkpoint_root() -> str:
    """Prefer env override, otherwise use repo-local `checkpoints/`."""
    return os.getenv("CHECKPOINT_ROOT", os.path.join(rootutils.find_root(".project-root"), "checkpoints"))


def build_loggers(cfg):
    loggers = []
    if cfg.wandb.use_wandb:
        from lightning.pytorch.loggers import WandbLogger

        wandb_logger = WandbLogger(
            project=cfg.wandb.wandb_project,
            name=cfg.exp_name,
            group=cfg.wandb.group,
            dir=os.getenv("WANDB_DIR", "."),
        )
        loggers.append(wandb_logger)

    if cfg.comet.use_comet:
        from lightning.pytorch.loggers import CometLogger

        comet_logger = CometLogger(project=cfg.comet.group, name=cfg.exp_name)
        loggers.append(comet_logger)

    return loggers


def build_callbacks(cfg, model):
    run_id = os.getenv("SLURM_JOB_ID", "local")
    run_name = f"run_{run_id}_params_{humanize.intword(model.total_params)}"

    checkpoint_dir = os.path.join(default_checkpoint_root(), cfg.exp_name, cfg.model_name, run_name)
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="{epoch}",
        monitor="loss/val",
        save_last=True,
        mode="min",
        verbose=True,
    )

    return [checkpoint_callback]


def train(cfg):
    loggers = build_loggers(cfg)

    log.info(f"Instantiating datamodule <{cfg.data.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data.datamodule, _recursive_=False)

    log.info(f"Instantiating model <{cfg.force_field_module._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.force_field_module)

    callbacks = build_callbacks(cfg, model)

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=loggers)

    log_hyperparameters({"cfg": cfg, "datamodule": datamodule, "model": model, "callbacks": callbacks, "trainer": trainer})

    log.info(OmegaConf.to_yaml(cfg))
    trainer.fit(model, datamodule, ckpt_path=cfg.checkpoint_path)
    trainer.test(model, dataloaders=datamodule.val_dataloader())


@hydra.main(config_path="./configs/", config_name="train_omol", version_base="1.2")
def main(cfg):
    log.info(f"Working directory : {os.getcwd()}")
    log.info(f"Output directory  : {hydra.core.hydra_config.HydraConfig.get().runtime.output_dir}")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    L.seed_everything(cfg.seed)
    train(cfg)


if __name__ == "__main__":
    main()
