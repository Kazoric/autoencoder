from torch import Tensor
import torch.nn as nn

from models.base import BaseAE

# Definition of the AE
class AE(BaseAE):
    def __init__(self, input_dim: int = 784, latent_dim: int = 2):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
            nn.Sigmoid()
        )

    def encode(self, x: Tensor) -> Tensor:
        x = x.view(x.size(0), -1)
        return self.encoder(x)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    def forward(self, x: Tensor) -> dict:
        z = self.encode(x)
        return {
            "reconstruction": self.decode(z),
            "latent": z,
        }