import logging
import numpy as np
import torch
import lightning as L
from torch.nn import ModuleDict
from torchmetrics import MeanMetric
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from fairchem.core.modules.loss import DDPLoss
from src.utils.file_utils import load_reference
from nets.mup import mup_init, get_mup_multipliers, build_optimizer_param_groups
import schedulefree


log = logging.getLogger(__name__)


class GraphModel(L.LightningModule):
    def __init__(
        self,
        net,
        optimizer,
        train_augmentation,
        reference_path,
        compile,
        train_mean=None,
        train_rmsd=None,
        num_batches=None,
        base_net=None,
        flops_coef=6,
    ):
        super().__init__()

        # muP scaling
        self.base_net = base_net
        if base_net is not None:
            self.mup_multipliers = get_mup_multipliers(base_net, net)
            mup_init(net, self.mup_multipliers)
        else:
            self.mup_multipliers = None

        self.net = net
        self.optimizer = optimizer
        self.flops_coef = flops_coef

        model_parameters = filter(lambda p: p.requires_grad, self.net.parameters())
        self.total_params = getattr(self.net, "num_params", sum(np.prod(p.size()) for p in model_parameters))

        self.train_augmentation = train_augmentation
        self.train_mean = train_mean
        self.train_rmsd = train_rmsd
        self.num_batches = num_batches  # to estimate train mean and rmsd on the fly

        log.info(f"Total params: {self.total_params}")

        self.save_hyperparameters(logger=False, ignore=["net", "base_net"])

        self.train_metrics = ModuleDict(
            {
                "loss": MeanMetric(),
                "f_mae": MeanMetric(),
                "e_mae": MeanMetric(),
                "f_loss": MeanMetric(),
                "e_loss": MeanMetric(),
                "rot_loss": MeanMetric(),
                "total": MeanMetric(),
            }
        )

        self.val_metrics = ModuleDict(
            {
                "loss": MeanMetric(),
                "f_mae": MeanMetric(),
                "e_mae": MeanMetric(),
                "f_loss": MeanMetric(),
                "e_loss": MeanMetric(),
                "total": MeanMetric(),
            }
        )

        self.test_metrics = ModuleDict(
            {
                "loss": MeanMetric(),
                "f_mae": MeanMetric(),
                "e_mae": MeanMetric(),
                "f_loss": MeanMetric(),
                "e_loss": MeanMetric(),
                "total": MeanMetric(),
            }
        )

        self.e_weight = self.hparams.optimizer.e_weight
        self.f_weight = self.hparams.optimizer.f_weight

        self.element_references = load_reference(reference_path)

        self.e_loss_fn = DDPLoss(loss_name=self.hparams.optimizer.e_loss_name, reduction="mean")
        self.f_loss_fn = DDPLoss(loss_name=self.hparams.optimizer.f_loss_name, reduction="mean")

        self.token_processed = 0
        self.total_flops_used = 0

    @torch.no_grad()
    def compute_stats(self, dataset=None):
        """Estimate mean/std over a subset of training batches for normalization."""

        from torch.utils.data import DataLoader
        from fairchem.core.datasets.atomic_data import atomicdata_list_to_batch

        if dataset is None:
            dataset = self.trainer.datamodule.datasets["train"]

        dataloader = DataLoader(
            dataset,
            batch_size=256,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
            collate_fn=atomicdata_list_to_batch,
        )
        num_batches = len(dataloader) if self.num_batches is None else self.num_batches

        all_ys = []
        for i, batch in tqdm(enumerate(dataloader), total=num_batches, desc="Estimating mean/std"):
            if i == num_batches:
                break
            batch = batch.to(self.element_references.element_references.device)
            energy = self.element_references.apply_refs(batch, batch.energy)
            all_ys.append(energy)

        all_ys = torch.cat(all_ys, dim=0)
        train_mean = torch.mean(all_ys, dim=0).item()
        rmsd = (((all_ys - train_mean) ** 2).sum() / max(len(all_ys) - 1, 1)).sqrt().item()

        self.log("train mean", train_mean)
        self.log("train std", rmsd)  # keep backward-compatible name
        return train_mean, rmsd

    def forward(self, data):
        e_gt, f_gt = data.energy, data.forces
        preds = self.net(data)
        e_pred, f_pred = preds["energy"], preds["forces"]
        return e_pred.view(-1), e_gt.view(-1), f_pred, f_gt

    def on_train_start(self):
        self.log("total_parameters", self.total_params)

        if self.train_mean is None or self.train_rmsd is None:
            self.train_mean, self.train_rmsd = self.compute_stats()

    def on_train_epoch_start(self) -> None:
        for metric in self.train_metrics.values():
            metric.reset()
        self.set_optimizer_state("train")

    def on_validation_epoch_start(self) -> None:
        for metric in self.val_metrics.values():
            metric.reset()

    def validation_step(self, batch, batch_idx):
        return self._shared_eval(batch, "val")

    def on_test_epoch_start(self) -> None:
        for metric in self.test_metrics.values():
            metric.reset()
 
    def test_step(self, batch, batch_idx):
        return self._shared_eval(batch, "test")

    def on_validation_epoch_end(self):
        self.log("token_processed", self.token_processed)
        self.log("total_flops_used", self.total_flops_used)

    def set_optimizer_state(self, state: str):
        opts = self.optimizers()
        if not isinstance(opts, list):
            opts = [opts]

        for opt in opts:
            if isinstance(opt, schedulefree.AdamWScheduleFree):
                if state == "train":
                    opt.train()
                elif state == "eval":
                    opt.eval()
                else:
                    raise ValueError(f"Unknown train state {state}")

    def training_step(self, batch, batch_idx):
        batch.z = batch.atomic_numbers.long()
        self._accumulate_tokens(batch)
        loss, log_dict = self._compute_loss(batch)
        self._log_stage_metrics(log_dict, self.train_metrics, "train", batch.num_graphs, on_step=True, on_epoch=True)
        return loss

    def on_after_backward(self) -> None:
        if self.trainer.global_step % 100 == 0:
            for name, param in self.named_parameters():
                if param.grad is not None:
                    # Compute L2 norm of gradients
                    grad_norm = param.grad.detach().norm(2).item()
                    # Log to default logger (e.g., TensorBoard)
                    self.log(f"grad_norm/{name}", grad_norm, prog_bar=False)

    def _shared_eval(self, batch, stage: str):
        batch.z = batch.atomic_numbers.long()
        loss, log_dict = self._compute_loss(batch)
        metrics = getattr(self, f"{stage}_metrics")
        self._log_stage_metrics(log_dict, metrics, stage, batch.num_graphs, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def _compute_loss(self, batch):
        e_pred, e_gt, f_pred, f_gt = self(batch)

        e_gt = self.element_references.apply_refs(batch, e_gt)

        e_loss = self.e_loss_fn(e_pred, (e_gt - self.train_mean) / self.train_rmsd, batch.natoms)
        f_loss = self.f_loss_fn(f_pred, f_gt / self.train_rmsd, batch.natoms)
        loss = self.e_weight * e_loss + self.f_weight * f_loss

        if not torch.isfinite(loss).all():
            raise ValueError("NaN detected in loss")

        e_err = torch.nn.functional.l1_loss(e_pred * self.train_rmsd + self.train_mean, e_gt).detach()
        f_err = torch.nn.functional.l1_loss(f_pred * self.train_rmsd, f_gt).detach()
        total = (e_err + f_err) / 2

        log_dict = dict(loss=loss, f_mae=f_err, e_mae=e_err, total=total, f_loss=f_loss, e_loss=e_loss)
        return loss, log_dict

    def _log_stage_metrics(self, log_dict, metrics, stage: str, batch_size: int, on_step=False, on_epoch=True, prog_bar=False):
        for key, val in log_dict.items():
            metrics[key](val)
            self.log(
                f"{key}/{stage}",
                metrics[key],
                on_step=on_step,
                on_epoch=on_epoch,
                prog_bar=prog_bar or key == "loss",
                batch_size=batch_size,
            )

    def _accumulate_tokens(self, batch):
        self.token_processed += batch.atomic_numbers.shape[0]
        self.total_flops_used = self.flops_coef * self.token_processed * self.total_params
        self.log("token_processed", self.token_processed)
        self.log("total_flops_used", self.total_flops_used)

    def configure_optimizers(self):
        parameters_dict = build_optimizer_param_groups(
            self.net,
            self.mup_multipliers,
            self.hparams.optimizer.name == "adamw",
            {"lr": self.hparams.optimizer.lr, "weight_decay": self.hparams.optimizer.weight_decay},
        )
        self.free_scheduler = False

        if self.hparams.optimizer.name == "adam":
            optimizer = torch.optim.Adam(parameters_dict)
        elif self.hparams.optimizer.name == "adamw":
            optimizer = torch.optim.AdamW(parameters_dict)
        elif self.hparams.optimizer.name == "free":
            optimizer = schedulefree.AdamWScheduleFree(parameters_dict)
            self.free_scheduler = True
            return optimizer
        else:
            raise NotImplemented

        total_steps = self.trainer.estimated_stepping_batches

        if self.hparams.optimizer.scheduler_name == "cosine_annealing":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_steps, eta_min=self.hparams.optimizer.lr_min
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",
                    "frequency": 1,
                },
            }
        elif self.hparams.optimizer.scheduler_name == "cosine_annealing_ws":
            scheduler = get_cosine_schedule_with_warmup(
                optimizer,
                num_warmup_steps=int(self.hparams.optimizer.num_warmup_steps * total_steps),
                num_training_steps=total_steps,
            )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": "step",
                    "frequency": 1,
                },
            }
        else:
            return {"optimizer": optimizer}

    def setup(self, stage: str) -> None:
        """Lightning hook that is called at the beginning of fit (train + validate), validate,
        test, or predict.

        This is a good hook when you need to build models dynamically or adjust something about
        them. This hook is called on every process when using DDP.

        :param stage: Either `"fit"`, `"validate"`, `"test"`, or `"predict"`.
        """
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def train(self, mode: bool = True) -> None:
        self.net.train(mode)
        if self.free_scheduler:
            self.optimizers().train()

    def eval(self) -> None:
        self.net.eval()
        if self.free_scheduler:
            self.optimizers().eval()

    def on_validation_model_eval(self) -> None:
        # at the start of validation
        self.net.eval()
        if self.free_scheduler:
            self.optimizers().eval()

    def on_validation_model_train(self) -> None:
        # right after validation ends, before next training epoch
        self.net.train()
        if self.free_scheduler:
            self.optimizers().train()

    def on_test_model_eval(self) -> None:
        self.net.eval()
        if self.free_scheduler:
            self.optimizers().eval()

    def on_test_model_train(self) -> None:
        self.net.train()
        if self.free_scheduler:
            self.optimizers().train()

    def on_predict_model_eval(self) -> None:
        # redundant with on_predict_start(), but for completeness
        self.net.eval()
        if self.free_scheduler:
            self.optimizers().eval()
