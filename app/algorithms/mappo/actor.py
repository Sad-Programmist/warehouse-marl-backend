import torch.nn as nn


class MAPPOActor(nn.Module):
    def __init__(self, input_dim: int, num_actions: int, hidden_dim: int = 128):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, num_actions),
        )

    def forward(self, x):
        return self.model(x)