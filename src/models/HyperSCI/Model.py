import datetime
import math
import numpy as np
import torch
from torch import nn
from torch.nn import Module, Parameter
import torch.nn.functional as F
from sklearn import metrics
import torch_geometric.nn as gnn
from torch_geometric.nn import GCNConv, GATConv
from src.models.HyperSCI.utils import get_hyperedge_attr
from dataclasses import dataclass

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


@dataclass
class CausalAttributionResult:
    """Container for causal attribution results"""
    y_pred: torch.Tensor              # [N] - Factual predictions
    y0_pred: torch.Tensor             # [N] - Potential outcome Y(0) (control)
    y1_pred: torch.Tensor             # [N] - Potential outcome Y(1) (treated)
    ite: torch.Tensor                 # [N] - Individual Treatment Effects τ_i = y1_i - y0_i
    node_importance: torch.Tensor     # [N] - Normalized importance scores |ITE|
    causal_graph_mask: torch.Tensor   # [N] - Binary mask of important nodes
    rep: torch.Tensor                 # [N, h_dim] - Node representations


class HyperSCI(nn.Module):
    def __init__(
        self, 
        x_dim: int,
        h_dim: int = 64,
        g_dim: int = 64,
        n_out: int = 1,
        dropout: float = 0.1,
        encoder: str = 'gat',
        skip: str = '23',
        num_gnn_layer: int = 2,
        phi_layer: int = 2,
        activate: bool = True,
        importance_threshold: float = 0.5,
        graph_model: str = 'hyper',  # unused but kept for compatibility
    ):
        super(HyperSCI, self).__init__()
        self.h_dim = h_dim
        self.n_out = n_out
        self.g_dim = g_dim
        self.dropout = dropout
        self.encoder = encoder
        self.skip_type = skip
        self.num_gnn_layer = num_gnn_layer
        self.phi_layer = phi_layer
        self.activate = activate
        self.importance_threshold = importance_threshold

        self.phi_x = nn.Sequential(nn.Linear(x_dim, self.h_dim).to(device)) if self.phi_layer == 1 else \
            nn.Sequential(nn.Linear(x_dim, self.h_dim).to(device), nn.ReLU().to(device), nn.Linear(self.h_dim, self.h_dim).to(device))
        self.phi_x_p = nn.Sequential(nn.Linear(x_dim, self.h_dim).to(device), nn.ReLU().to(device), nn.Linear(self.h_dim, self.h_dim).to(device))

        if self.encoder == 'gat':
            self.hgnn = gnn.HypergraphConv(self.h_dim, self.g_dim, use_attention=True, heads=2, concat=False, dropout=0.5).to(device)
            self.hgnn_more = [gnn.HypergraphConv(self.g_dim, self.g_dim, use_attention=True, heads=2, concat=False, dropout=0.5).to(device) for i in range(self.num_gnn_layer-1)]
        elif self.encoder == 'gcn':
            self.hgnn = gnn.HypergraphConv(self.h_dim, self.g_dim).to(device)
            self.hgnn_more = [gnn.HypergraphConv(self.g_dim, self.g_dim).to(device) for i in range(self.num_gnn_layer-1)]
        else:
            self.hgnn = nn.Sequential(nn.Linear(self.h_dim, self.g_dim).to(device))  # MLP
            self.hgnn_more = [nn.Sequential(nn.Linear(self.g_dim, self.g_dim).to(device)) for i in range(self.num_gnn_layer-1)]

        if self.skip_type == '123':
            self.y_rep_dim = x_dim + self.h_dim + self.g_dim
        elif self.skip_type == '23':  # phi_x + g_rep
            self.y_rep_dim = self.h_dim + self.g_dim

        # prediction for potential outcome
        self.out_t00 = [nn.Linear(self.y_rep_dim, self.y_rep_dim).to(device) for i in range(self.n_out)]
        self.out_t10 = [nn.Linear(self.y_rep_dim, self.y_rep_dim).to(device) for i in range(self.n_out)]
        self.out_t01 = nn.Linear(self.y_rep_dim, 1).to(device)
        self.out_t11 = nn.Linear(self.y_rep_dim, 1).to(device)

    def forward(self, features, treatments, hyperedge_index):
        phi_x = self.phi_x(features)
        phi_x_t = torch.mul(treatments.view(-1,1), phi_x)
        phi_x_p = phi_x  # if use phi_x_p, set self.phi_x_p(features)

        hyperedge_attr = None
        if self.encoder == 'gat':
            # Pass treatments as node_weights to correctly compute mean of active nodes
            hyperedge_attr = get_hyperedge_attr(phi_x_t, hyperedge_index, type='mean', node_weights=treatments)
        if self.encoder == 'gat' or self.encoder == 'gcn':
            rep_hgnn = self.hgnn(x=phi_x_t, hyperedge_index=hyperedge_index, hyperedge_attr=hyperedge_attr)  # hypergnn
            for i in range(self.num_gnn_layer-1):
                if self.activate:
                    rep_hgnn = F.relu(rep_hgnn)
                if self.encoder == 'gat':
                    # For subsequent layers, we should ideally track "active" status, 
                    # but rep_hgnn already incorporates the zeroing from the first layer.
                    # However, get_hyperedge_attr uses the input features to compute the mean.
                    # If we pass rep_hgnn, it has zeros for masked nodes (if GNN preserves zeros).
                    # But GNN mixes information.
                    # For simplicity, we keep using treatments as weights, assuming masked nodes stay "irrelevant".
                    hyperedge_attr = get_hyperedge_attr(rep_hgnn, hyperedge_index, type='mean', node_weights=treatments)
                rep_hgnn = self.hgnn_more[i](x=rep_hgnn, hyperedge_index=hyperedge_index, hyperedge_attr=hyperedge_attr)
        else:  # mlp
            rep_hgnn = self.hgnn(phi_x_t)
            for i in range(self.num_gnn_layer - 1):
                if self.activate:
                    rep_hgnn = F.relu(rep_hgnn)
                rep_hgnn = self.hgnn_more[i](rep_hgnn)
        if self.activate:
            rep_hgnn = F.relu(rep_hgnn)
        rep_hgnn = F.dropout(rep_hgnn, self.dropout, training=self.training)

        if self.skip_type == '123':
            rep_post_0 = torch.cat([features, torch.zeros_like(phi_x_p), rep_hgnn], dim=1)
            rep_post_1 = torch.cat([features, phi_x_p, rep_hgnn], dim=1)
        elif self.skip_type == '23':
            rep_post_0 = torch.cat([torch.zeros_like(phi_x_p), rep_hgnn], dim=1)
            rep_post_1 = torch.cat([phi_x_p, rep_hgnn], dim=1)

        # potential outcome
        if self.n_out == 0:
            y00 = rep_post_0
            y10 = rep_post_1
        for i in range(self.n_out):
            y00 = F.relu(self.out_t00[i](rep_post_0))
            y10 = F.relu(self.out_t10[i](rep_post_1))

        y0_pred = self.out_t01(y00).view(-1)
        y1_pred = self.out_t11(y10).view(-1)

        results = {'y1_pred':  y1_pred,  'y0_pred': y0_pred, 'rep': phi_x}

        return results

    def compute_ite(
        self,
        features: torch.Tensor,
        hyperedge_index: torch.Tensor,
    ) -> CausalAttributionResult:
        """
        Compute Individual Treatment Effects for all nodes.
        
        The ITE (τ_i) tells us how much the prediction changes when a node
        is treated vs. control: τ_i = Y_i(1) - Y_i(0)
        
        High |τ_i| = high causal importance for the outcome.
        
        Args:
            features: Node features [N, x_dim]
            hyperedge_index: Hyperedge incidence [2, E]
            
        Returns:
            CausalAttributionResult with ITE and importance scores
        """
        num_nodes = features.size(0)
        
        # Treatment condition: all nodes treated (T=1)
        treatments_1 = torch.ones(num_nodes, device=features.device)
        results_1 = self.forward(features, treatments_1, hyperedge_index)
        
        # Control condition: all nodes control (T=0)
        treatments_0 = torch.zeros(num_nodes, device=features.device)
        results_0 = self.forward(features, treatments_0, hyperedge_index)
        
        # Extract potential outcomes
        y1_pred = results_1['y1_pred']  # Y(1): outcome under treatment
        y0_pred = results_0['y0_pred']  # Y(0): outcome under control
        
        # Factual predictions (using treatment condition)
        y_pred = y1_pred
        
        # Individual Treatment Effect: τ_i = P(Y=1|T=1) - P(Y=1|T=0)
        # Convert logits to probabilities
        p1 = torch.sigmoid(y1_pred)
        p0 = torch.sigmoid(y0_pred)
        ite = p1 - p0  # [N]
        
        # Normalize importance scores (absolute ITE)
        abs_ite = torch.abs(ite)
        if abs_ite.max() > 0:
            node_importance = abs_ite / abs_ite.max()
        else:
            node_importance = abs_ite
            
        # Extract causal graph: binary mask of important nodes
        causal_graph_mask = (node_importance > self.importance_threshold).float()
        
        return CausalAttributionResult(
            y_pred=y_pred,
            y0_pred=y0_pred,
            y1_pred=y1_pred,
            ite=ite,
            node_importance=node_importance,
            causal_graph_mask=causal_graph_mask,
            rep=results_1['rep'],
        )


class GraphSCI(nn.Module):
    def __init__(self, args, x_dim):
        super(GraphSCI, self).__init__()

        self.h_dim = args.h_dim
        self.n_out = args.n_out
        self.g_dim = args.g_dim
        self.dropout = args.dropout
        self.encoder = args.encoder
        self.skip_type = args.skip
        self.num_gnn_layer = args.num_gnn_layer
        self.phi_layer = args.phi_layer
        self.activate = args.activate

        self.phi_x = nn.Sequential(nn.Linear(x_dim, self.h_dim).to(device)) if self.phi_layer == 1 else \
            nn.Sequential(nn.Linear(x_dim, self.h_dim).to(device), nn.ReLU().to(device),nn.Linear(self.h_dim, self.h_dim).to(device))

        self.phi_x_p = nn.Sequential(nn.Linear(x_dim, self.h_dim).to(device), nn.ReLU().to(device),
                                   nn.Linear(self.h_dim, self.h_dim).to(device))

        if self.encoder == 'gcn':
            self.gnn = GCNConv(self.h_dim, self.g_dim).to(device)
            self.gnn_more = [GCNConv(self.g_dim, self.g_dim).to(device) for i in range(self.num_gnn_layer - 1)]
        else:
            self.gnn = nn.Sequential(nn.Linear(self.h_dim, self.g_dim).to(device))  # MLP
            self.gnn_more = [nn.Sequential(nn.Linear(self.g_dim, self.g_dim).to(device)) for i in range(self.num_gnn_layer - 1)]

        if self.skip_type == '123':
            self.y_rep_dim = x_dim + self.h_dim + self.g_dim
        elif self.skip_type == '23':  # phi_x + g_rep
            self.y_rep_dim = self.h_dim + self.g_dim

        # potential outcome
        self.out_t00 = [nn.Linear(self.y_rep_dim, self.y_rep_dim).to(device) for i in range(self.n_out)]
        self.out_t10 = [nn.Linear(self.y_rep_dim, self.y_rep_dim).to(device) for i in range(self.n_out)]
        self.out_t01 = nn.Linear(self.y_rep_dim, 1).to(device)
        self.out_t11 = nn.Linear(self.y_rep_dim, 1).to(device)

    def forward(self, features, treatments, edge_index):
        phi_x = self.phi_x(features)
        phi_x_p = phi_x  # self.phi_x_p(features)
        phi_x_t = torch.mul(treatments.view(-1, 1), phi_x)

        if self.encoder == 'gcn':
            rep_gnn = self.gnn(x=phi_x_t, edge_index=edge_index)  # hypergnn
            for i in range(self.num_gnn_layer - 1):
                if self.activate:
                    rep_gnn = F.relu(rep_gnn)
                rep_gnn = self.gnn_more[i](x=rep_gnn, edge_index=edge_index)
        else:
            rep_gnn = self.gnn(phi_x_t)
            for i in range(self.num_gnn_layer - 1):
                if self.activate:
                    rep_gnn = F.relu(rep_gnn)
                rep_gnn = self.gnn_more[i](rep_gnn)
        if self.activate:
            rep_gnn = F.relu(rep_gnn)
        rep_gnn = F.dropout(rep_gnn, self.dropout, training=self.training)
        rep_post_0 = torch.cat([torch.zeros_like(phi_x_p), rep_gnn], dim=1)
        rep_post_1 = torch.cat([phi_x_p, rep_gnn], dim=1)

        # prediction for potential outcome
        if self.n_out == 0:
            y00 = rep_post_0
            y10 = rep_post_1
        for i in range(self.n_out):
            y00 = F.relu(self.out_t00[i](rep_post_0))
            #y00 = F.dropout(y00, self.dropout, training=self.training)
            y10 = F.relu(self.out_t10[i](rep_post_1))
            #y10 = F.dropout(y10, self.dropout, training=self.training)

        y0_pred = self.out_t01(y00).view(-1)
        y1_pred = self.out_t11(y10).view(-1)

        results = {'y1_pred': y1_pred, 'y0_pred': y0_pred, 'rep': phi_x}

        return results