import torch
from torch import nn

class gumbel_sigmoid(nn.Module):
    tau: float
    hard: bool
    def __init__(self, tau: float = 1.0, hard: bool = False):
        super(gumbel_sigmoid, self).__init__()
        self.tau = tau
        self.hard = hard

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        gumbels = -torch.empty_like(logits).exponential_().log()
        gumbels = (logits + gumbels) / self.tau
        y_soft = torch.sigmoid(gumbels)

        if self.hard:
            y_hard = (y_soft > 0.5).float()
            ret = y_hard - y_soft.detach() + y_soft
        else:
            ret = y_soft
        return ret