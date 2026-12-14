import torch
from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F

from models.base import BaseAE

class VAE(BaseAE):
    def __init__(self, input_dim: int = 784, latent_dim: int = 2):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 64)
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
            nn.Sigmoid()
        )

    def _encode_params(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = x.view(x.size(0), -1)
        h = F.relu(self.fc1(x))
        h = F.relu(self.fc2(h))
        return self.fc_mu(h), self.fc_logvar(h)

    def encode(self, x: Tensor) -> Tensor:
        mu, logvar = self._encode_params(x)
        return self.reparameterize(mu, logvar)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: Tensor) -> dict:
        mu, logvar = self._encode_params(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return {
            "reconstruction": reconstruction,
            "latent": z,
            "mu": mu,
            "logvar": logvar,
        }