import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

from data.transforms import add_gaussian_noise


def show_latent_map(model, z_points, labels, device, use_classifier: bool = False):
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

    img_display = ax_img.imshow(np.zeros((28, 28)), cmap='gray', vmin=0, vmax=1)
    ax_img.set_title("Generated Digit (X=0.00, Y=0.00)")
    ax_img.axis('off')

    def update_image(event):
        if event.inaxes == ax_map:
            if event.name == 'button_press_event' or event.button == 1:
                x, y = event.xdata, event.ydata
                cursor_dot.set_data([x], [y])

                with torch.no_grad():
                    z_tensor = torch.tensor([[x, y]], dtype=torch.float32).to(device)
                    generated = model.ae.decode(z_tensor)
                    title = f"Generated | X={x:.2f}, Y={y:.2f}"
                    if use_classifier:
                        probs = F.softmax(model.classifier(z_tensor), dim=1)
                        pred_digit = probs.argmax().item()
                        confidence = probs.max().item() * 100
                        title = f"Generated: {pred_digit} ({confidence:.0f}%) | X={x:.2f}, Y={y:.2f}"

                img_display.set_data(generated.view(28, 28).cpu().numpy())
                ax_img.set_title(title)
                fig.canvas.draw_idle()

    fig.canvas.mpl_connect('button_press_event', update_image)
    fig.canvas.mpl_connect('motion_notify_event', update_image)

    print("Window ready! Move the cursor between the colored clusters.")
    plt.show()


def show_latent_grid(model, device, n: int = 15, limit: float = 3.0, save_path: str = None):
    digit_size = 28
    figure = np.zeros((digit_size * n, digit_size * n))

    grid_x = np.linspace(-limit, limit, n)
    grid_y = np.linspace(limit, -limit, n)

    model.eval()
    with torch.no_grad():
        zs = torch.tensor(
            [[xi, yi] for yi in grid_y for xi in grid_x],
            dtype=torch.float32,
        ).to(device)
        decoded = model.ae.decode(zs).view(-1, digit_size, digit_size).cpu().numpy()

    idx = 0
    for i in range(n):
        for j in range(n):
            figure[i * digit_size:(i + 1) * digit_size,
                   j * digit_size:(j + 1) * digit_size] = decoded[idx]
            idx += 1

    plt.figure(figsize=(10, 10))
    plt.imshow(figure, cmap='gray')

    pixel_ticks = np.arange(digit_size // 2, n * digit_size, digit_size)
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

    noisy = add_gaussian_noise(images, std=noise_std)

    with torch.no_grad():
        outputs = model(noisy)
        denoised = outputs["reconstruction"].view(-1, 28, 28).cpu().numpy()
        preds = None
        if use_classifier:
            preds = outputs["logits"].argmax(dim=1).cpu().numpy()

    fig, axes = plt.subplots(3, n, figsize=(1.5 * n, 4.5))
    if n == 1:
        axes = axes.reshape(3, 1)

    for j in range(n):
        axes[0, j].imshow(images[j].view(28, 28).cpu().numpy(), cmap='gray')
        axes[0, j].set_title(str(labels[j].item()))
        axes[1, j].imshow(noisy[j].view(28, 28).cpu().numpy(), cmap='gray')
        axes[2, j].imshow(denoised[j], cmap='gray')
        if preds is not None:
            axes[2, j].set_title(f"pred {preds[j]}")

    for r, name in enumerate(["Original", f"Noisy (std={noise_std})", "Denoised"]):
        axes[r, 0].set_ylabel(name)

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    plt.show()