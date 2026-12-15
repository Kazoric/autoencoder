import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from data.transforms import add_gaussian_noise


def show_latent_map(model, z_points, labels, device, use_classifier: bool = False,
                    img_size: int = 28, in_channels: int = 1):
    z_points = z_points.cpu().numpy()
    labels = labels.cpu().numpy()

    fig, (ax_map, ax_img) = plt.subplots(1, 2, figsize=(12, 5))
    plt.subplots_adjust(wspace=0.3)

    scatter = ax_map.scatter(z_points[:, 0], z_points[:, 1], c=labels, cmap='tab10', alpha=0.7, s=15)
    cbar = plt.colorbar(scatter, ax=ax_map, ticks=range(10))
    cbar.set_label('Actual Digit')
    ax_map.set_title("Latent Space Structured by the Classifier" if use_classifier else "Latent Space")
    ax_map.set_xlabel("X Dimension")
    ax_map.set_ylabel("Y Dimension")
    ax_map.grid(True, linestyle='--', alpha=0.3)

    cursor_dot, = ax_map.plot([0], [0], 'ro', markersize=8)

    img_display = ax_img.imshow(np.zeros((img_size, img_size)), cmap='gray', vmin=0, vmax=1)
    ax_img.set_title("Generated Digit (X=0.00, Y=0.00)")
    ax_img.axis('off')

    def update_image(event):
        if event.inaxes == ax_map:
            if event.name == 'button_press_event' or event.button == 1:
                x, y = event.xdata, event.ydata
                cursor_dot.set_data([x], [y])

                with torch.no_grad():
                    z_tensor = torch.tensor([[x, y]], dtype=torch.float32).to(device)
                    generated = model.ae.decode(z_tensor).view(-1, in_channels, img_size, img_size)
                    title = f"Generated | X={x:.2f}, Y={y:.2f}"
                    if use_classifier:
                        probs = F.softmax(model.classifier(z_tensor), dim=1)
                        pred_digit = probs.argmax().item()
                        confidence = probs.max().item() * 100
                        title = f"Generated: {pred_digit} ({confidence:.0f}%) | X={x:.2f}, Y={y:.2f}"

                img = generated[0]
                img = img.permute(1, 2, 0).cpu().numpy() if in_channels == 3 else img[0].cpu().numpy()
                img_display.set_data(img)
                ax_img.set_title(title)
                fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', update_image)
    fig.canvas.mpl_connect('motion_notify_event', update_image)

    print("Window ready! Move the cursor between the colored clusters.")
    plt.show()


def show_latent_grid(model, device, n: int = 15, limit: float = 3.0,
                     img_size: int = 28, in_channels: int = 1, save_path: str = None):
    model.eval()
    with torch.no_grad():
        grid_x = np.linspace(-limit, limit, n)
        grid_y = np.linspace(limit, -limit, n)
        zs = torch.tensor(
            [[xi, yi] for yi in grid_y for xi in grid_x],
            dtype=torch.float32,
        ).to(device)
        decoded = model.ae.decode(zs).view(-1, in_channels, img_size, img_size).cpu().numpy()

    if in_channels == 1:
        figure = np.zeros((img_size * n, img_size * n))
    else:
        figure = np.zeros((img_size * n, img_size * n, in_channels))

    idx = 0
    for i in range(n):
        for j in range(n):
            tile = decoded[idx][0] if in_channels == 1 else decoded[idx].transpose(1, 2, 0)
            figure[i * img_size:(i + 1) * img_size,
                   j * img_size:(j + 1) * img_size] = tile
            idx += 1

    plt.figure(figsize=(10, 10))
    plt.imshow(figure, cmap='gray' if in_channels == 1 else None)

    pixel_ticks = np.arange(img_size // 2, n * img_size, img_size)
    plt.xticks(pixel_ticks, np.round(grid_x, 1))
    plt.yticks(pixel_ticks, np.round(grid_y, 1))
    plt.xlabel("Dimension latente X")
    plt.ylabel("Dimension latente Y")
    plt.title(f"Mosaïque de l'espace latent ({n}x{n})")

    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()


def show_denoising(model, images, labels, device, use_classifier: bool = False,
                   noise_std: float = 0.3, n: int = 8):
    model.eval()
    images = images[:n].to(device)
    labels = labels[:n]
    n = images.size(0)
    in_channels = images.size(1)
    img_size = images.size(-1)

    noisy = add_gaussian_noise(images, std=noise_std)

    with torch.no_grad():
        outputs = model(noisy)
        denoised = outputs["reconstruction"].view(-1, in_channels, img_size, img_size).cpu()
        preds = None
        if use_classifier:
            logits = outputs["logits"]
            if labels.dim() > 1:
                preds = (logits > 0).float().cpu().numpy()
            else:
                preds = logits.argmax(dim=1).cpu().numpy()

    def as_img(t):
        return t.permute(1, 2, 0).numpy() if in_channels == 3 else t[0].numpy()

    fig, axes = plt.subplots(3, n, figsize=(1.5 * n, 4.5))
    if n == 1:
        axes = axes.reshape(3, 1)

    for j in range(n):
        axes[0, j].imshow(as_img(images[j].cpu()))
        if labels.dim() == 1:
            axes[0, j].set_title(str(labels[j].item()))
        else:
            axes[0, j].set_title(f"attrs {np.flatnonzero(labels[j].numpy())}")
        axes[1, j].imshow(as_img(noisy[j].cpu()))
        axes[2, j].imshow(as_img(denoised[j]))
        if preds is not None:
            if labels.dim() == 1:
                axes[2, j].set_title(f"pred {preds[j]}")
            else:
                axes[2, j].set_title(f"pred {np.flatnonzero(preds[j])}")

    for r, name in enumerate(["Original", f"Noisy (std={noise_std})", "Denoised"]):
        axes[r, 0].set_ylabel(name)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.show()