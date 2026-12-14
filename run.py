import torch
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

from models.ae_model import AEModel
from models.linear import AE

# MNIST Data Preparation
transform = transforms.ToTensor()
train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=2500, shuffle=False)

# Combined Loss Function (Reconstruction + optional Classification)
def joint_loss(recon_x, x, class_logits, labels, cls_weight=50.0):
    BCE = F.binary_cross_entropy(recon_x.view(-1, 784), x.view(-1, 784), reduction='sum')
    if class_logits is None:
        return BCE
    # Classification error (multiplied by cls_weight to enforce separation)
    CLS = F.cross_entropy(class_logits, labels, reduction='sum')
    return BCE + (cls_weight * CLS)

# Training configuration: switch to False to train the AE alone
use_classifier = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AEModel(
    ae_class=AE,
    ae_kwargs={"input_dim": 784, "latent_dim": 2},
    num_classes=10 if use_classifier else None,
    use_classifier=use_classifier,
).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
epochs = 20

print("Training the AE + Classifier..." if use_classifier else "Training the AE...")
for epoch in range(epochs):
    total_loss = 0
    correct = 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        class_logits = outputs.get("logits", None)
        loss = joint_loss(outputs["reconstruction"], images, class_logits, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        if use_classifier:
            preds = class_logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
        
    msg = f"Epoch {epoch+1}/{epochs} - Loss: {total_loss/len(train_dataset):.2f}"
    if use_classifier:
        acc = 100 * correct / len(train_dataset)
        msg += f" - Classifier Accuracy: {acc:.1f}%"
    print(msg)

# Extracting Coordinates and Preparing the Interface
model.eval()
with torch.no_grad():
    images, labels = next(iter(test_loader))
    z_points = model.ae.encode(images.view(-1, 28 * 28).to(device)).cpu().numpy()
    labels = labels.numpy()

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
                generated = model.ae.decode(z_tensor).view(28, 28).cpu().numpy()
                title = f"Generated | X={x:.2f}, Y={y:.2f}"
                if use_classifier:
                    # The classifier also predicts which digit is displayed under your cursor!
                    probs = F.softmax(model.classifier(z_tensor), dim=1)
                    pred_digit = probs.argmax().item()
                    confidence = probs.max().item() * 100
                    title = f"Generated: {pred_digit} ({confidence:.0f}%) | X={x:.2f}, Y={y:.2f}"
            
            img_display.set_data(generated)
            ax_img.set_title(title)
            fig.canvas.draw_idle()

fig.canvas.mpl_connect('button_press_event', update_image)
fig.canvas.mpl_connect('motion_notify_event', update_image)

print("Window ready! Move the cursor between the colored clusters.")
plt.show()