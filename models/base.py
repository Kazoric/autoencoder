from torch import Tensor
from torch import nn
from abc import abstractmethod

class BaseAE(nn.Module):
    def __init__(self):
        super().__init__()

    def encode(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def decode(self, z: Tensor) -> Tensor:
        raise NotImplementedError

    @abstractmethod
    def forward(self, *inputs: Tensor) -> Tensor:
        pass