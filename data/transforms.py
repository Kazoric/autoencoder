import torch
from torch import Tensor

def add_gaussian_noise(images: Tensor, std: float = 0.3) -> Tensor:
    noise = torch.randn_like(images) * std
    return (images + noise).clamp(0.0, 1.0)