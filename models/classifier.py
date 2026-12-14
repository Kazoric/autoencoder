import torch.nn as nn

# Definition of the VAE
class Classifier(nn.Module):
    def __init__(self, latent_dim=2, num_classes=10):
        super().__init__()
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.classifier(x)
        return x