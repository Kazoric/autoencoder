import torch
from torch import Tensor

from losses.recon import recon_loss
from losses.classification import classification_loss

def vae_loss(outputs, images, labels=None, beta: float = 1.0, cls_weight: float = 50.0,
             multilabel: bool = False) -> dict:
    losses = recon_loss(outputs, images)
    mu: Tensor = outputs["mu"]
    logvar: Tensor = outputs["logvar"]
    KL = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    losses["kl"] = KL
    losses.update(classification_loss(outputs, labels, multilabel=multilabel))

    total = losses["recon"] + beta * KL
    if "cls" in losses:
        total = total + cls_weight * losses["cls"]
    losses["loss"] = total
    return losses