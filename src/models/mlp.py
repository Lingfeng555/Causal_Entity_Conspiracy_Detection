import torch
from torch import nn

class mlp(nn.Module):
    def __init__(self, input_dim: int, 
                 hidden_dims: list[int], 
                 output_dim: int, 
                 dropout: float = 0.0, 
                 activation: nn.Module = nn.ReLU()):
        super(mlp, self).__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(activation)
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)