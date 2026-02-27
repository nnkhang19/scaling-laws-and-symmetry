# Scaling Laws and Symmetry: Evidence from Neural Force Fields
[![OpenReview](https://img.shields.io/badge/OpenReview-qyjaVda7t2-red)](https://openreview.net/forum?id=qyjaVda7t2)



<div style="border:1px solid #e0e0e0; background:#f7f7f7; padding:12px 14px; border-radius:8px;">
<strong>Abstract</strong><br>
We present an empirical study in the geometric task of learning interatomic potentials, which shows equivariance matters even more at larger scales; we show a clear power-law scaling behaviour with respect to data, parameters and compute with “architecture-dependent exponents”. In particular, we observe that equivariant architectures, which leverage task symmetry, scale better than non-equivariant models. Moreover, among equivariant architectures, higher-order representations translate to better scaling exponents. Our analysis also suggests that for compute-optimal training, the data and model sizes should scale in tandem regardless of the architecture. At a high level, these results suggest that, contrary to common belief, we should not leave it to the model to discover fundamental inductive biases such as symmetry, especially as we scale, because they change the inherent difficulty of the task and its scaling laws.
</div>

## Quick Start
1. Install dependencies (Python 3.10+ recommended):
   - PyTorch + CUDA
   - Lightning
   - Torch Geometric
   - Hydra
   - fairchem
   - tqdm, humanize, schedulefree
   - wandb or comet-ml (optional)
2. Set the data root:
```
export DATA_PATH=/path/to/data
```
3. Run training:
```
python train_omol.py exp_name=scaling-laws model_name=mpnn
```

## Key Configs
- `configs/train_omol.yaml` — entry point; defaults for data, model, trainer, logging.
- `configs/data/omol.yaml` — dataset paths, batch sizes, and dataloader settings.
- `configs/force_field_module/*.yaml` — model families and optimizer settings.
- `configs/trainer/default.yaml` — Lightning trainer settings.

## Repository Layout
- `train_omol.py` — Hydra entry script.
- `src/model/omol_module.py` — LightningModule wrapper around force-field networks.
- `src/data/omol_module.py` — LightningDataModule using OMol shards via `fairchem`.
- `nets/` — model implementations.
- `utils/` — shared helpers (logging, geometry, graph utilities).

## Dataset
OpenMolecule is available at https://huggingface.co/facebook/OMol25. 
```
$DATA_PATH/open_mol/neutral_train
$DATA_PATH/open_mol/neutral_val
```

## Citation
If you use this code, please cite the following: 
```bibtex
@inproceedings{
ngo2026scaling,
title={Scaling Laws and Symmetry, Evidence from Neural Force Fields},
author={Khang Ngo and Siamak Ravanbakhsh},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=qyjaVda7t2}
}
```