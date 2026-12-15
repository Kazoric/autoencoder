from data.transforms import add_gaussian_noise


class Trainer:
    def __init__(self, model, optimizer, loss_fn, device, noise_std: float = 0.0):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.noise_std = noise_std

    def train_epoch(self, loader):
        self.model.train()
        total_loss = 0
        correct = 0
        classified = 0

        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            inputs = add_gaussian_noise(images, std=self.noise_std) if self.noise_std > 0 else images

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            losses = self.loss_fn(outputs, images, labels)
            losses["loss"].backward()
            self.optimizer.step()

            total_loss += losses["loss"].item()
            logits = outputs.get("logits", None)
            if logits is not None:
                if labels.dim() > 1:
                    preds = (logits > 0).float()
                    correct += (preds == labels).sum().item()
                    classified += labels.numel()
                else:
                    preds = logits.argmax(dim=1)
                    correct += (preds == labels).sum().item()
                    classified += labels.size(0)

        metrics = {"loss": total_loss / len(loader.dataset)}
        if classified > 0:
            metrics["accuracy"] = 100 * correct / classified
        return metrics

    def train(self, loader, epochs, log_fn=print):
        for epoch in range(epochs):
            metrics = self.train_epoch(loader)
            msg = f"Epoch {epoch+1}/{epochs}"
            for name, value in metrics.items():
                msg += f" - {name.capitalize()}: {value:.2f}"
            log_fn(msg)