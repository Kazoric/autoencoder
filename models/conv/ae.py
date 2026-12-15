from torch import Tensor
import torch.nn as nn

from models.base import BaseAE

class ConvAE(BaseAE):
    def __init__(self, in_channels: int = 1, latent_dim: int = 2, img_size: int = 28):
        super().__init__()

        sizes = [img_size]
        for _ in range(3):
            sizes.append((sizes[-1] - 1) // 2 + 1)
        self.feature_hw = sizes[3]
        self.feature_dim = 64 * self.feature_hw ** 2

        ops = []
        h = self.feature_hw
        for k in range(2, -1, -1):
            ops.append(sizes[k] - (2 * h - 1))
            h = sizes[k]

        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
        )
        self.fc_enc = nn.Linear(self.feature_dim, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, self.feature_dim)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=ops[0]),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 32, kernel_size=3, stride=2, padding=1, output_padding=ops[1]),
            nn.ReLU(),
            nn.ConvTranspose2d(32, in_channels, kernel_size=3, stride=2, padding=1, output_padding=ops[2]),
            nn.Sigmoid(),
        )

    def encode(self, x: Tensor) -> Tensor:
        h = self.encoder(x)
        return self.fc_enc(h.view(h.size(0), -1))

    def decode(self, z: Tensor) -> Tensor:
        h = self.fc_dec(z).view(z.size(0), 64, self.feature_hw, self.feature_hw)
        return self.decoder(h)

    def forward(self, x: Tensor) -> dict:
        z = self.encode(x)
        return {
            "reconstruction": self.decode(z),
            "latent": z,
        }