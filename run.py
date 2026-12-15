import torch
import torch.optim as optim

from core import Trainer, evaluate, get_latent_points, show_latent_map, show_latent_grid, show_denoising
from data import DATASETS, get_loaders
from losses import recon_loss, joint_loss, vae_loss
from models.ae_model import AEModel
from models.linear import AE, VAE
from models.conv import ConvAE, ConvVAE

# ============================ Configuration ============================
# Edit this block only; everything below adapts automatically.

CONFIG = {
    "dataset": "mnist",         # mnist | fashion_mnist | celeba
    "model": "conv_vae",        # ae | vae | conv_ae | conv_vae
    "latent_dim": 2,
    "loss": "vae",              # recon | joint | vae
    "use_classifier": True,
    "cls_weight": 50.0,
    "beta": 1.0,
    "noise_std": 0.2,           # > 0 enables denoising training
    "epochs": 20,
    "lr": 1e-3,
    "batch_size": 128,
    "test_batch_size": 2500,
}

MODELS = {
    "ae": AE,
    "vae": VAE,
    "conv_ae": ConvAE,
    "conv_vae": ConvVAE,
}


def build_model(config: dict, dataset: dict) -> AEModel:
    name = config["model"]
    ae_class = MODELS[name]
    if name in ("ae", "vae"):
        ae_kwargs = {"input_dim": dataset["in_channels"] * dataset["img_size"] ** 2}
    else:
        ae_kwargs = {"in_channels": dataset["in_channels"], "img_size": dataset["img_size"]}
    ae_kwargs["latent_dim"] = config["latent_dim"]

    return AEModel(
        ae_class=ae_class,
        ae_kwargs=ae_kwargs,
        num_classes=dataset["num_classes"] if config["use_classifier"] else None,
        use_classifier=config["use_classifier"],
    )


def build_loss(config: dict, dataset: dict):
    multilabel = dataset["multilabel"]
    name = config["loss"]
    if name == "recon":
        return recon_loss
    if name == "joint":
        return lambda outputs, images, labels: joint_loss(
            outputs, images, labels, cls_weight=config["cls_weight"], multilabel=multilabel
        )
    if name == "vae":
        return lambda outputs, images, labels: vae_loss(
            outputs, images, labels, beta=config["beta"],
            cls_weight=config["cls_weight"], multilabel=multilabel
        )
    raise ValueError(f"Unknown loss: {name}")


# ================================ Data =================================
dataset_info = DATASETS[CONFIG["dataset"]]
train_loader, test_loader = get_loaders(
    CONFIG["dataset"], CONFIG["batch_size"], CONFIG["test_batch_size"]
)

# ================================ Run ==================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_model(CONFIG, dataset_info).to(device)
optimizer = optim.Adam(model.parameters(), lr=CONFIG["lr"])
loss_fn = build_loss(CONFIG, dataset_info)

trainer = Trainer(model, optimizer, loss_fn=loss_fn, device=device,
                  noise_std=CONFIG["noise_std"])
trainer.train(train_loader, epochs=CONFIG["epochs"])

metrics = evaluate(model, test_loader, device, loss_fn=loss_fn)
print("Test (clean) - " + ", ".join(f"{name}: {value:.2f}" for name, value in metrics.items()))

if CONFIG["noise_std"] > 0:
    metrics = evaluate(model, test_loader, device, loss_fn=loss_fn,
                       noise_std=CONFIG["noise_std"])
    print("Test (noisy) - " + ", ".join(f"{name}: {value:.2f}" for name, value in metrics.items()))

z_points, labels = get_latent_points(model, test_loader, device)
show_latent_map(model, z_points, labels, device, use_classifier=CONFIG["use_classifier"], img_size=dataset_info["img_size"], in_channels=dataset_info["in_channels"])
show_latent_grid(model, device, save_path="grille_vae_mnist.png", img_size=dataset_info["img_size"], in_channels=dataset_info["in_channels"])

images, labels = next(iter(test_loader))
show_denoising(model, images, labels, device,
               use_classifier=CONFIG["use_classifier"])