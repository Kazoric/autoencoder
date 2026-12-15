from torch.utils.data import DataLoader
from torchvision import datasets, transforms

DATASET_ROOT = "datasets"

def get_mnist_loaders(batch_size: int, test_batch_size: int, root: str = DATASET_ROOT):
    transform = transforms.ToTensor()
    train_dataset = datasets.MNIST(root=root, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=root, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=test_batch_size, shuffle=False)
    return train_loader, test_loader