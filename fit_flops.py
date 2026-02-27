"""Estimate FLOPs/token/params for a given model config."""

import os
import logging

import hydra
import lightning as L
import pandas as pd
import torch
from fairchem.core.components.common.flops_profile import get_flops_profile
from lightning import LightningDataModule, LightningModule
from omegaconf import DictConfig
from tqdm import tqdm

import rootutils

log = logging.getLogger(__name__)

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


def train(cfg: DictConfig):
    log.info(f"Instantiating datamodule <{cfg.data.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data.datamodule, _recursive_=False)
    datamodule.setup(None)

    log.info(f"Instantiating model <{cfg.force_field_module._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.force_field_module)

    device = "cuda"
    net = model.net.to(device)
    num_batches = 20

    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    flops_records = []

    for i, batch in tqdm(enumerate(datamodule.train_dataloader()), total=num_batches, desc="Profiling FLOPs"):
        if i == num_batches:
            break
        batch.z = batch.atomic_numbers
        input_data = batch.to(device)
        flops = get_flops_profile(net, input_data, verbose=False)
        num_tokens = input_data.atomic_numbers.shape[0]
        flops_records.append((flops, num_tokens, trainable_params))

    df = pd.DataFrame(flops_records, columns=["flops", "num_tokens", "num_params"])
    os.makedirs("csv", exist_ok=True)
    file_path = f"csv/{cfg.model_name}.csv"
    write_header = not os.path.exists(file_path)
    df.to_csv(file_path, mode="a", index=False, header=write_header)


@hydra.main(config_path="./configs/", config_name="train_omol", version_base="1.2")
def main(cfg: DictConfig):
    log.info(f"Working directory : {os.getcwd()}")
    log.info(f"Output directory  : {hydra.core.hydra_config.HydraConfig.get().runtime.output_dir}")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    L.seed_everything(cfg.seed)
    train(cfg)


if __name__ == "__main__":
    main()
