from copy import deepcopy
from numpy import printoptions
from torch import nn
import torch
from torch import Tensor
from torch_cluster import radius_graph
from torch_scatter import scatter
from typing import Optional, Tuple
from torch_geometric.nn.norm import GraphNorm
import math

from nets.faenet.utils import GaussianSmearing, swish, pbc_preprocess, base_preprocess
from nets.egnn.layer import MC_E_GCL, E_GCL, unsorted_segment_mean, unsorted_segment_sum
from nets.mup import MuReadout


class EGNN(nn.Module):
    def __init__(self, 
        hidden_channels, 
        in_edge_nf=0, 
        act_fn=nn.SiLU(), 
        n_layers=4, 
        residual=True, 
        attention=False, 
        normalize=False, 
        tanh=False, 
        max_atom_type=100, 
        cutoff=5.0, 
        max_num_neighbors=32, 
        use_pbc=False, 
        init_std = 0.02
    ):
        '''
        :param max_atom_type: Number of features for 'h' at the input
        :param hidden_channels: Number of hidden features
        :param in_edge_nf: Number of features for the edge features
        :param act_fn: Non-linearity
        :param n_layers: Number of layer for the EGNN
        :param residual: Use residual connections, we recommend not changing this one
        :param attention: Whether using attention or not
        :param normalize: Normalizes the coordinates messages such that:
                    instead of: x^{l+1}_i = x^{l}_i + Σ(x_i - x_j)phi_x(m_ij)
                    we get:     x^{l+1}_i = x^{l}_i + Σ(x_i - x_j)phi_x(m_ij)/||x_i - x_j||
                    We noticed it may help in the stability or generalization in some future works.
                    We didn't use it in our paper.
        :param tanh: Sets a tanh activation function at the output of phi_x(m_ij). I.e. it bounds the output of
                        phi_x(m_ij) which definitely improves in stability but it may decrease in accuracy.
                        We didn't use it in our paper.
        '''

        super(EGNN, self).__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.max_atom_type = max_atom_type
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors
        self.init_std = init_std


        self.type_embedding = nn.Embedding(max_atom_type, hidden_channels)

        self.num_gaussians = in_edge_nf
        self.distance_expansion = GaussianSmearing(0.0, self.cutoff, self.num_gaussians)
        

        for i in range(0, n_layers):
            self.add_module("gcl_%d" % i, E_GCL(
                self.hidden_channels, self.hidden_channels, self.hidden_channels, edges_in_d=in_edge_nf,
                act_fn=act_fn, residual=residual, attention=attention, normalize=normalize, tanh=tanh,
                use_pbc=use_pbc))

        self.out_norm = nn.LayerNorm(hidden_channels)
        
        self.energy_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(), 
            nn.Linear(hidden_channels, 1)
        )

        self.scalar_scale = 1
        self.scalar_offset = 0
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.init_std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.init_std)

    def set_scalar_stat(self, scalar_scale, scalar_offset):
        self.scalar_scale = scalar_scale
        self.scalar_offset = scalar_offset

    def forward(self, data):
        z, pos, batch = data.z, data.pos, data.batch
        
        h = self.type_embedding(z)
        pos.requires_grad_(True)

        x = pos  
        
            
        z, batch, edge_index, rel_pos, edge_weight = base_preprocess(
            data, self.cutoff, self.max_num_neighbors
        )

        edge_attr = self.distance_expansion(edge_weight)  # RBF of pairwise distances
                
        for i in range(0, self.n_layers):
            h, x, _ = self._modules["gcl_%d" % i](h, edge_index, x, edge_attr=edge_attr)

        h = self.out_norm(h)
        h = self.energy_head(h)

        energy = scatter(h, batch, dim=0, reduce='add')  
        force = -1 * (
            torch.autograd.grad(
                energy,
                pos,
                grad_outputs=torch.ones_like(energy),
                create_graph=True,
            )[0]
        )
            
        outputs = {'energy' : energy, 'forces' : force }
        return outputs



class MC_EGNN(nn.Module):
    def __init__(self, 
        hidden_channels, 
        in_edge_nf=0, 
        act_fn=nn.SiLU(), 
        n_layers=4, 
        residual=True, 
        attention=False, 
        normalize=False, 
        tanh=False, 
        max_atom_type=100, 
        cutoff=5.0, 
        max_num_neighbors=32, 
        use_pbc=False, 
        init_std = 0.02, 
        coords_weight = 1.0, 
        num_vectors = 4, 
        direct_forces = True

    ):
        '''
        :param max_atom_type: Number of features for 'h' at the input
        :param hidden_channels: Number of hidden features
        :param in_edge_nf: Number of features for the edge features
        :param act_fn: Non-linearity
        :param n_layers: Number of layer for the EGNN
        :param residual: Use residual connections, we recommend not changing this one
        :param attention: Whether using attention or not
        :param normalize: Normalizes the coordinates messages such that:
                    instead of: x^{l+1}_i = x^{l}_i + Σ(x_i - x_j)phi_x(m_ij)
                    we get:     x^{l+1}_i = x^{l}_i + Σ(x_i - x_j)phi_x(m_ij)/||x_i - x_j||
                    We noticed it may help in the stability or generalization in some future works.
                    We didn't use it in our paper.
        :param tanh: Sets a tanh activation function at the output of phi_x(m_ij). I.e. it bounds the output of
                        phi_x(m_ij) which definitely improves in stability but it may decrease in accuracy.
                        We didn't use it in our paper.
        '''

        super().__init__()
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.max_atom_type = max_atom_type
        self.cutoff = cutoff
        self.max_num_neighbors = max_num_neighbors
        self.init_std = init_std


        self.type_embedding = nn.Embedding(max_atom_type, hidden_channels)

        self.num_gaussians = in_edge_nf
        self.distance_expansion = GaussianSmearing(0.0, self.cutoff, self.num_gaussians)
        

        for i in range(0, n_layers):
            self.add_module("gcl_%d" % i, MC_E_GCL(
                self.hidden_channels, 
                self.hidden_channels, 
                self.hidden_channels, 
                edges_in_d=in_edge_nf,
                act_fn=act_fn, 
                residual=residual, 
                attention=attention, 
                normalize=normalize, 
                tanh=tanh,
                use_pbc=use_pbc, 
                coords_weight=coords_weight, 
                num_vectors_in=1 if i == 0 else num_vectors, 
                num_vectors_out=num_vectors, 
                last_layer = False))

        # self.out_norm = GraphNorm(hidden_channels)
        self.energy_decoder = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(), 
            MuReadout(hidden_channels, 1)
        )

        if direct_forces:
            # self.force_decoder = nn.Linear(num_vectors, 1, bias = False)
            self.force_decoder = MuReadout(num_vectors, 1, bias = False)
         

        self.direct_forces = direct_forces
        self.reset_parameters()
    
    def reset_parameters(self):
        """Resets all learnable parameters of the module."""
        for child in self.children():
            if hasattr(child, "reset_parameters"):
                assert isinstance(child, nn.Module)
                assert callable(child.reset_parameters)
                child.reset_parameters()
            else:
                if hasattr(child, "weight"):
                    nn.init.xavier_uniform_(child.weight)
                if hasattr(child, "bias"):
                    child.bias.data.fill_(0)

    def forward(self, data):
        z, pos, batch = data.z, data.pos, data.batch
        
        h = self.type_embedding(z)

        if not self.direct_forces:
            pos.requires_grad_(True)

        x = pos  
         
        z, batch, edge_index, rel_pos, edge_weight = base_preprocess(
            data, self.cutoff, self.max_num_neighbors
        )

        edge_attr = self.distance_expansion(edge_weight)  # RBF of pairwise distances
                
        for i in range(0, self.n_layers):
            h, x, _ = self._modules["gcl_%d" % i](h, edge_index, x, edge_attr=edge_attr)

        # h = self.out_norm(h)
        h = self.energy_decoder(h)

        energy = scatter(h, batch, dim=0, reduce='add')  

        if self.direct_forces:
            force = self.force_decoder(x).flatten(-2, -1) 
        else:
            force = -1 * (
                torch.autograd.grad(
                    energy,
                    pos,
                    grad_outputs=torch.ones_like(energy),
                    create_graph=True,
                )[0]
            )

        outputs = {'energy' : energy, 'forces' : force }
        return outputs