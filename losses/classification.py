import torch.nn.functional as F

def classification_loss(outputs, labels, multilabel: bool = False) -> dict:
    logits = outputs.get("logits", None)
    if logits is None or labels is None:
        return {}
    if multilabel:
        CLS = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction='sum')
    else:
        CLS = F.cross_entropy(logits, labels, reduction='sum')
    return {"cls": CLS}