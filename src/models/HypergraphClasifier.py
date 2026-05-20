from typing import Literal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv, HGTConv
from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool

# Hypergraph to Graph Attention Network
class HyperGAT(nn.Module):
    def __init__(
        self,
        entity_in_dim: int,
        hyper_in_dim: int,
        hidden_dim: int,
        out_dim: int,
        heads: int,
        dropout: float,
    ):
        super(HyperGAT, self).__init__()
        self.dropout = dropout

        self.conv1 = HeteroConv({
            ('entity', 'incidence', 'hyperedge'): GATConv(
                (entity_in_dim, hyper_in_dim),
                hidden_dim,
                heads=heads,
                concat=True,
                dropout=dropout,
                add_self_loops=False,
            ),
            ('hyperedge', 'rev_incidence', 'entity'): GATConv(
                (hyper_in_dim, entity_in_dim),
                hidden_dim,
                heads=heads,
                concat=True,
                dropout=dropout,
                add_self_loops=False,
            ),
        }, aggr='sum')

        hidden_out = hidden_dim * heads

        self.conv2 = HeteroConv({
            ('entity', 'incidence', 'hyperedge'): GATConv(
                (hidden_out, hidden_out),
                out_dim,
                heads=1,
                concat=False,
                dropout=dropout,
                add_self_loops=False,
            ),
            ('hyperedge', 'rev_incidence', 'entity'): GATConv(
                (hidden_out, hidden_out),
                out_dim,
                heads=1,
                concat=False,
                dropout=dropout,
                add_self_loops=False,
            ),
        }, aggr='sum')

    def forward(self, x_dict, edge_index_dict, batch_dict=None):
        x_dict = self.conv1(x_dict, edge_index_dict)

        x_dict = {
            t: F.elu(F.dropout(x, p=self.dropout, training=self.training))
            for t, x in x_dict.items()
        }

        x_dict = self.conv2(x_dict, edge_index_dict)
        return x_dict

class HGTEncoder(nn.Module):
    def __init__(self, metadata, in_channels_dict, hidden_dim, num_layers, heads):
        super().__init__()

        self.node_types, _ = metadata

        self.layers = nn.ModuleList()

        # Primera capa: in -> hidden
        self.layers.append(
            HGTConv(
                in_channels=in_channels_dict,  # dict por tipo de nodo
                out_channels=hidden_dim,
                metadata=metadata,
                heads=heads,
            )
        )

        # Resto de capas: hidden -> hidden
        for _ in range(num_layers - 1):
            self.layers.append(
                HGTConv(
                    in_channels={nt: hidden_dim for nt in self.node_types},
                    out_channels=hidden_dim,
                    metadata=metadata,
                    heads=heads,
                )
            )

        self.act = nn.ReLU()

    def forward(self, x_dict, edge_index_dict):
        for conv in self.layers:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {k: self.act(v) for k, v in x_dict.items()}
        return x_dict

class HyperHGT(nn.Module):
    """
    Heterogeneous Graph Transformer for the entity/hyperedge bipartite hypergraph.
    Encodes per-node-type features to a shared hidden dim, applies two HGTConv layers,
    and returns a dict of node-type embeddings.
    """

    entity_in_dim: int
    hyper_in_dim: int
    hidden_dim: int
    out_dim: int
    heads: int
    dropout: float
    num_layers: int

    def __init__(
        self,
        entity_in_dim: int,
        hyper_in_dim: int,
        hidden_dim: int,
        out_dim: int,
        heads: int,
        dropout: float,
        num_layers: int,
    ):
        super(HyperHGT, self).__init__()
        self.dropout = dropout

        # Per-type input encoders to project to a common hidden size, this allows HGTConv to receive entities and hyperedges features of different dims
        self.encoders = nn.ModuleDict({
            'entity': nn.Linear(entity_in_dim, hidden_dim),
            'hyperedge': nn.Linear(hyper_in_dim, hidden_dim),
        })

        # Metadata: node types and edge types used by HGTConv
        node_types = ['entity', 'hyperedge']
        edge_types = [
            ('entity', 'incidence', 'hyperedge'),
            ('hyperedge', 'rev_incidence', 'entity'),
        ]
        metadata = (node_types, edge_types)

        # First HGT encoder
        self.hgt_encoder = HGTEncoder(
            metadata=metadata,
            in_channels_dict={
                'entity': hidden_dim,
                'hyperedge': hidden_dim,
            },
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            heads=heads,
        )

        # Final layer (single head) to produce out_dim per node
        self.conv2 = HGTConv(
            in_channels=hidden_dim,
            out_channels=out_dim,
            metadata=metadata,
            heads=1
        )

    def forward(self, x_dict, edge_index_dict, batch_dict=None):
        # Project inputs to shared hidden_dim
        x = {}
        for t, feat in x_dict.items():
            if t in self.encoders:
                x[t] = F.elu(self.encoders[t](feat))
            else:
                # If an unexpected type appears, pass it through
                x[t] = feat

        # HGT layers
        x = self.hgt_encoder(x, edge_index_dict)
        x = {t: F.elu(F.dropout(h, p=self.dropout, training=self.training)) for t, h in x.items()}
        x = self.conv2(x, edge_index_dict)
        return x

class HypergraphClassifier(nn.Module):
    out_dim: int
    def __init__(self, 
                 entity_in_dim, 
                 hyper_in_dim,
                 hidden_dim, 
                 out_dim, 
                 heads,
                 dropout, 
                 num_classes,
                 feature_extractor: Literal['HyperGAT', 'HyperHGT'],
                 num_layers: int,
                 ):
        super(HypergraphClassifier, self).__init__()
        self.out_dim = out_dim
        if feature_extractor == 'HyperGAT':
            self.feature_extractor = HyperGAT(
                entity_in_dim,
                hyper_in_dim,
                hidden_dim,
                out_dim,
                heads,
                dropout,
            )
        elif feature_extractor == 'HyperHGT':
            self.feature_extractor = HyperHGT(
                entity_in_dim,
                hyper_in_dim,
                hidden_dim,
                out_dim,
                heads,
                dropout,
                num_layers=num_layers,
            )
        self.classifier = nn.Linear(out_dim * 2, num_classes)

    def forward(self, x_dict, edge_index_dict, batch_dict):
        x_dict = self.feature_extractor(x_dict, edge_index_dict, batch_dict)
        ent = x_dict['entity']      # [N_total_ent, out_dim]
        hyp = x_dict['hyperedge']   # [N_total_hyp, out_dim]

        ent_batch = batch_dict['entity']       # [N_total_ent]
        hyp_batch = batch_dict['hyperedge']    # [N_total_hyp]

        g_ent = global_mean_pool(ent, ent_batch)   # [B, out_dim]
        g_hyp = global_mean_pool(hyp, hyp_batch)   # [B, out_dim]

        g_all = torch.cat([g_ent, g_hyp], dim=-1)  # [B, 2*out_dim]

        logits = self.classifier(g_all)           # [B, num_classes]
        batched_convoluted_graph = x_dict
        return logits, batched_convoluted_graph