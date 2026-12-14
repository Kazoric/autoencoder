from torch import Tensor
import torch.nn as nn

from models.base import BaseAE

class ConvAE(BaseAE):
    def __init__(self, in_channels: int = 1, latent_dim: int = 2):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
        )
        self.fc_enc = nn.Linear(64 * 4 * 4, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, 64 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, in_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: Tensor) -> Tensor:
        h = self.encoder(x)
        return self.fc_enc(h.view(h.size(0), -1))

    def decode(self, z: Tensor) -> Tensor:
        h = self.fc_dec(z).view(z.size(0), 64, 4, 4)
        return self.decoder(h)

    def forward(self, x: Tensor) -> dict:
        z = self.encode(x)
        return {
            "reconstruction": self.decode(z),
            "latent": z,
        }