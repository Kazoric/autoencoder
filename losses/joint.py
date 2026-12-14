import torch.nn.functional as F

from losses.recon import recon_loss

def joint_loss(outputs, images, labels=None, cls_weight=50.0):
    losses = recon_loss(outputs, images)
    total = losses["recon"]

    logits = outputs.get("logits", None)
    if logits is not None and labels is not None:
        CLS = F.cross_entropy(logits, labels, reduction='sum')
        total = total + cls_weight * CLS
        losses["cls"] = CLS

    losses["loss"] = total
    return losses