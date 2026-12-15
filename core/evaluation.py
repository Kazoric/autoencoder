import torch
from torch import Tensor

from data.transforms import add_gaussian_noise


@torch.no_grad()
def get_latent_points(model, loader, device) -> tuple[Tensor, Tensor]:
    model.eval()
    images, labels = next(iter(loader))
    z = model.ae.encode(images.to(device)).cpu()
    return z, labels


@torch.no_grad()
def evaluate(model, loader, device, loss_fn, noise_std: float = 0.0) -> dict:
    model.eval()
    totals: dict = {}
    n = 0
    correct = 0
    classified = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        inputs = add_gaussian_noise(images, std=noise_std) if noise_std > 0 else images
        outputs = model(inputs)
        losses = loss_fn(outputs, images, labels)
        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + value.item()

        logits = outputs.get("logits", None)
        if logits is not None:
            if labels.dim() > 1:
                preds = (logits > 0).float()
                correct += (preds == labels).sum().item()
                classified += labels.numel()
            else:
                preds = logits.argmax(dim=1)
                correct += (preds == labels).sum().item()
                classified += labels.size(0)

        n += images.size(0)

    metrics = {name: value / n for name, value in totals.items()}
    if classified > 0:
        metrics["accuracy"] = 100 * correct / classified
    return metrics