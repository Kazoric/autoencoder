import torch
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from core import Trainer, evaluate, get_latent_points, show_latent_map, show_latent_grid, show_denoising
from data import get_mnist_loaders
from losses import recon_loss, joint_loss, vae_loss
from models.ae_model import AEModel
from models.linear import AE, VAE
from models.conv import ConvAE, ConvVAE

# ============================ Configuration ============================
# Edit this block only; everything below adapts automatically.

CONFIG = {
    "model": "conv_vae",        # ae | vae | conv_ae | conv_vae
    "latent_dim": 2,
    "loss": "vae",              # recon | joint | vae
    "use_classifier": True,
    "num_classes": 10,
    "cls_weight": 50.0,
    "beta": 1.0,
    "epochs": 20,
    "lr": 1e-3,
    "batch_size": 128,
    "test_batch_size": 2500,
}

MODELS = {
    "ae": (AE, {"input_dim": 784}),
    "vae": (VAE, {"input_dim": 784}),
    "conv_ae": (ConvAE, {"in_channels": 1}),
    "conv_vae": (ConvVAE, {"in_channels": 1}),
}


def build_model(config: dict) -> AEModel:
    ae_class, ae_kwargs = MODELS[config["model"]]
    return AEModel(
        ae_class=ae_class,
        ae_kwargs={**ae_kwargs, "latent_dim": config["latent_dim"]},
        num_classes=config["num_classes"] if config["use_classifier"] else None,
        use_classifier=config["use_classifier"],
    )


def build_loss(config: dict):
    name = config["loss"]
    if name == "recon":
        return recon_loss
    if name == "joint":
        return lambda outputs, images, labels: joint_loss(
            outputs, images, labels, cls_weight=config["cls_weight"]
        )
    if name == "vae":
        return lambda outputs, images, labels: vae_loss(
            outputs, images, labels, beta=config["beta"], cls_weight=config["cls_weight"]
        )
    raise ValueError(f"Unknown loss: {name}")


# ================================ Data =================================
train_loader, test_loader = get_mnist_loaders(
    CONFIG["batch_size"], CONFIG["test_batch_size"]
)
# transform = transforms.ToTensor()
# train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
# test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
# # train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=transform)
# # test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)

# train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
# test_loader = DataLoader(test_dataset, batch_size=CONFIG["test_batch_size"], shuffle=False)

# ================================ Run ==================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(CONFIG).to(device)
optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
loss_fn = build_loss(CONFIG)

trainer = Trainer(model, optimizer, loss_fn=loss_fn, device=device)
trainer.train(train_loader, epochs=CONFIG["epochs"])

metrics = evaluate(model, test_loader, device, loss_fn=loss_fn)
print("Test - " + ", ".join(f"{name}: {value:.2f}" for name, value in metrics.items()))

z_points, labels = get_latent_points(model, test_loader, device)
show_latent_map(model, z_points, labels, device, use_classifier=CONFIG["use_classifier"])
show_latent_grid(model, device)

images, labels = next(iter(test_loader))
show_denoising(model, images, labels, device,
               use_classifier=CONFIG["use_classifier"])