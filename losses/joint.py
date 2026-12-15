from losses.recon import recon_loss
from losses.classification import classification_loss

def joint_loss(outputs, images, labels=None, cls_weight: float = 50.0,
               multilabel: bool = False) -> dict:
    losses = recon_loss(outputs, images)
    losses.update(classification_loss(outputs, labels, multilabel=multilabel))

    total = losses["recon"]
    if "cls" in losses:
        total = total + cls_weight * losses["cls"]
    losses["loss"] = total
    return losses