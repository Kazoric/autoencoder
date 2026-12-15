from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

DATASET_ROOT = "datasets"

DATASETS = {
    "mnist": {"num_classes": 10, "in_channels": 1, "img_size": 28, "multilabel": False},
    "fashion_mnist": {"num_classes": 10, "in_channels": 1, "img_size": 28, "multilabel": False},
    "celeba": {"num_classes": 40, "in_channels": 3, "img_size": 64, "multilabel": True},
}


class BinaryAttributes(Dataset):
    def __init__(self, base: Dataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        image, attrs = self.base[idx]
        return image, (attrs > 0).float()


def get_loaders(name: str, batch_size: int, test_batch_size: int, root: str = DATASET_ROOT):
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASETS)}")

    to_tensor = transforms.ToTensor()

    if name in ("mnist", "fashion_mnist"):
        base = datasets.MNIST if name == "mnist" else datasets.FashionMNIST
        train = base(root=root, train=True, download=True, transform=to_tensor)
        test = base(root=root, train=False, download=True, transform=to_tensor)
    elif name == "celeba":
        prep = transforms.Compose([
            transforms.CenterCrop(148),
            transforms.Resize(DATASETS["celeba"]["img_size"]),
            transforms.ToTensor(),
        ])
        train = BinaryAttributes(datasets.CelebA(
            root=root, split="train", download=True, transform=prep, target_type="attr"
        ))
        test = BinaryAttributes(datasets.CelebA(
            root=root, split="test", download=True, transform=prep, target_type="attr"
        ))
    else:
        raise ValueError(f"Unknown dataset: {name}")

    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test, batch_size=test_batch_size, shuffle=False)
    return train_loader, test_loader