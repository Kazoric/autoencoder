import torch
from torch import Tensor

@torch.no_grad()
def get_latent_points(model, loader, device) -> tuple[Tensor, Tensor]:
    model.eval()
    images, labels = next(iter(loader))
    z = model.ae.encode(images.to(device)).cpu()
    return z, labels

@torch.no_grad()
def evaluate(model, loader, device, loss_fn) -> dict:
    model.eval()
    totals: dict = {}
    n = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        losses = loss_fn(outputs, images, labels)
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + value.item()
        n += images.size(0)

    return {name: value / n for name, value in totals.items()}