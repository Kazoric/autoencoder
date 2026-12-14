import torch.nn.functional as F

def classification_loss(outputs, labels) -> dict:
    logits = outputs.get("logits", None)
    if logits is None or labels is None:
        return {}
    CLS = F.cross_entropy(logits, labels, reduction='sum')
    return {"cls": CLS}