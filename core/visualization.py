import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np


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