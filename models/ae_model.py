from typing import Type

import torch.nn as nn

from models.base import BaseAE
from models.classifier import Classifier


class AEModel(nn.Module):
    def __init__(
        self,
        ae_class: Type[BaseAE],
        ae_kwargs: dict = None,
        num_classes: int = None,
        use_classifier: bool = False,
    ):
        super().__init__()

        ae_kwargs = ae_kwargs or {}
        self.ae = ae_class(**ae_kwargs)

        self.use_classifier = use_classifier

        if self.use_classifier:
            if num_classes is None:
                raise ValueError("num_classes must be provided when using classifier")

            self.classifier = Classifier(
                latent_dim=ae_kwargs.get("latent_dim", 2), num_classes=num_classes
            )

    def forward(self, x):
        z = self.ae.encode(x)
        reconstruction = self.ae.decode(z)

        outputs = {
            "reconstruction": reconstruction,
            "latent": z
        }

        if self.use_classifier:
            logits = self.classifier(z)
            outputs["logits"] = logits

        return outputs