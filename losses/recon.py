import torch.nn.functional as F

def recon_loss(outputs, images):
    recon_x = outputs["reconstruction"]
    BCE = F.binary_cross_entropy(recon_x, images.view_as(recon_x), reduction='sum')
    return {"loss": BCE, "recon": BCE}