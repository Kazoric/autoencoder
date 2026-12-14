
import torch.nn as nn

from models.linear.ae import AE
from models.classifier import Classifier


class AEModel(nn.Module):
    def __init__(self, input_dim=28 * 28, latent_dim=2, num_classes=None, use_classifier=False):
        super().__init__()

        self.ae = AE(input_dim=input_dim, latent_dim=latent_dim)

        self.use_classifier = use_classifier

        if self.use_classifier:
            if num_classes is None:
                raise ValueError("num_classes must be provided when using classifier")

            self.classifier = Classifier(latent_dim=latent_dim, num_classes=num_classes)

    def forward(self, x):
        # Encode
        z = self.ae.encode(x)

        # Decode
        reconstruction = self.ae.decode(z)

        outputs = {
            "reconstruction": reconstruction,
            "latent": z
        }

        # Optional classification
        if self.use_classifier:
            logits = self.classifier(z)
            outputs["logits"] = logits

        return outputs
