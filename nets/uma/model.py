import torch
import torch.nn as nn
from nets.uma.backbone import eSCNMDBackbone, Linear_Force_Head, Linear_Energy_Head

class EquivariantNet(nn.Module):
    def __init__(self, 
        max_num_elements: int = 100,
        sphere_channels: int = 128,
        lmax: int = 2,
        mmax: int = 2,
        grid_resolution: int | None = None,
        num_sphere_samples: int = 128, 
        otf_graph: bool = False,
        max_neighbors: int = 300,
        cutoff: float = 5.0,
        edge_channels: int = 128,
        distance_function: str = "gaussian",
        num_distance_basis: int = 512,
        direct_forces: bool = True,
        regress_forces: bool = True,
        regress_stress: bool = False,
        # escnmd specific
        num_layers: int = 2,
        hidden_channels: int = 128,
        norm_type: str = "rms_norm_sh",
        act_type: str = "gate",
        ff_type: str = "grid",
        activation_checkpointing: bool = False,
        chg_spin_emb_type: str = "pos_emb",
        cs_emb_grad: bool = False,
        dataset_emb_grad: bool = False,
        dataset_list: list[str] | None = None,
        use_dataset_embedding: bool = True,
        use_cuda_graph_wigner: bool = False,
        radius_pbc_version: int = 1,
        always_use_pbc: bool = True
    ):
        super().__init__()
        self.backbone = eSCNMDBackbone(
            max_num_elements, 
            sphere_channels, 
            lmax,
            mmax,
            grid_resolution,
            num_sphere_samples, 
            otf_graph, 
            max_neighbors,
            cutoff, 
            edge_channels,
            distance_function,
            num_distance_basis,
            direct_forces,
            regress_forces,
            regress_stress,
            # escnmd specific
            num_layers,
            hidden_channels,
            norm_type,
            act_type,
            ff_type,
            activation_checkpointing,
            chg_spin_emb_type,
            cs_emb_grad,
            dataset_emb_grad, 
            dataset_list, 
            use_dataset_embedding, 
            use_cuda_graph_wigner,
            radius_pbc_version,
            always_use_pbc,
        )
        self.energy_head = Linear_Energy_Head(self.backbone, reduce = 'sum')
        self.force_head = Linear_Force_Head(self.backbone)

    def forward(self, data):
        outputs = self.backbone(data)
        energy = self.energy_head(data, outputs)['energy']
        forces = self.force_head(data, outputs)['forces']
        return {'energy' : energy, 'forces' : forces}