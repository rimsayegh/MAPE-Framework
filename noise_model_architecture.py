import torch
import torch.nn as nn
import numpy as np
from torch.autograd import Variable
from utility_model_architecture import Net

device = ('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Computation device: {device}\n")


class NoiseModel(nn.Module):
    def __init__(self, obs_dim, h1=128, h2=128, h3=128):
        super().__init__()
        self.noise_net = Net(
            input_size=obs_dim,
            hidden_size1=h1,
            hidden_size2=h2,
            hidden_size3=h3,
            output_size=obs_dim
        )
        self.normal = torch.distributions.Normal(0.0, 1.0)

    def forward(self, obs):
        # obs: [B, obs_dim]
        B = torch.sigmoid(self.noise_net(obs))
        eps = self.normal.sample(B.shape).to(obs.device)
        noise = B * eps
        return noise, B
