import torch
import torch.nn as nn
from .mlp import mlp
from .gumbel_sigmoid import gumbel_sigmoid as Gumbel_sigmoid

# This class receives a padded sequence of entities and returns a binary tensor indicating which hyperlink belongs
# Each hyperlink is classified independently using mlp and gumbel sigmoid

class HyperLinkClassifier(nn.Module):

    entity_dim: int
    hidden_dim: list[int]
    num_hyperlink: int
    dropout_rate: float
    activation: nn.Module
    hyperlink_features_dim: int
    gumbel_sigmoid: Gumbel_sigmoid
    hyperlink_classifier: nn.Sequential
    hyperlink_features: nn.Embedding

    def __init__(self, 
                 num_hyperlink: int,
                 hyperlink_features_dim: int,
                 entity_dim: int, 
                 hidden_dim: list[int], 
                 activation: nn.Module, 
                 dropout_rate: float,
                 tau: float,
                 hard: bool
                 ):
        super(HyperLinkClassifier, self).__init__()

        self.entity_dim = entity_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = dropout_rate
        self.num_hyperlink = num_hyperlink
        self.activation = activation
        self.hyperlink_features_dim = hyperlink_features_dim
        self.gumbel_sigmoid = Gumbel_sigmoid(tau=tau, 
                                             hard=hard)

        self.hyperlink_classifier = nn.Sequential(
            mlp(input_dim=self.entity_dim, 
                hidden_dims=self.hidden_dim, 
                output_dim=self.num_hyperlink, 
                dropout=self.dropout_rate,
                activation=self.activation
                ),
            self.gumbel_sigmoid
        )

        self.hyperlink_features = nn.Embedding(self.num_hyperlink, self.hyperlink_features_dim)
        self.features_proyector = nn.Linear(self.hyperlink_features_dim +  entity_dim, self.hyperlink_features_dim)
    
    def forward(self, entity_representations: torch.Tensor, entity_padding: torch.Tensor, enriched_cls: torch.Tensor) -> torch.Tensor:
        """
        entity_representations: [B, N, D] tensor of entity representations
        entity_padding: [B, N] boolean tensor where True indicates padding positions
        returns: [B, N, num_hyperlink] tensor of logits for each hyperlink class
        """
        batch_size, num_entities, _ = entity_representations.size()

        # Apply the hyperlink classifier to all entity representations at once
        logits = self.hyperlink_classifier(entity_representations)  # [B, N, num_hyperlink]

        # Apply padding mask
        logits = logits.masked_fill(entity_padding.unsqueeze(-1), 0.0)

        # Use enriched CLS token to refine hyperlink features
        enriched_cls_expanded = enriched_cls.unsqueeze(1).expand(batch_size, self.num_hyperlink, -1)  # [B, num_hyperlink, D]
        hyperlink_features = self.hyperlink_features.weight.unsqueeze(0).expand(batch_size, -1, -1)  # [B, num_hyperlink, hf_dim]
        concat = torch.cat((hyperlink_features, enriched_cls_expanded), dim=-1)  # [B, num_hyperlink, hf_dim + D]
        hyperlink_features = self.features_proyector(concat)  # [B, num_hyperlink, hf_dim]
        
        return logits, hyperlink_features  # [B, N, num_hyperlink], [B, num_hyperlink, hyperlink_features_dim]

        

