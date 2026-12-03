"""Shared code for the training scripts: dataset, model, evaluation.

Not run directly. Imported by 03_train.py and 04_train_ddp.py.
"""
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def get_cifar10(data_dir="data"):
    """CIFAR-10: 50,000 train / 10,000 test images, 32x32 RGB, 10 classes."""
    normalize = T.Normalize(CIFAR_MEAN, CIFAR_STD)
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),  # light augmentation: random shift ...
        T.RandomHorizontalFlip(),     # ... and mirror
        T.ToTensor(),
        normalize,
    ])
    test_tf = T.Compose([T.ToTensor(), normalize])
    # download=True does nothing if the files are already in data_dir
    train_set = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    return train_set, test_set


def denormalize(x):
    """Undo Normalize, so images look normal in TensorBoard."""
    mean = torch.tensor(CIFAR_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=x.device).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def conv_bn(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


class Residual(nn.Module):
    """x + f(x): the skip connection that makes ResNets easy to train."""

    def __init__(self, channels):
        super().__init__()
        self.f = nn.Sequential(conv_bn(channels, channels), conv_bn(channels, channels))

    def forward(self, x):
        return x + self.f(x)


def make_model():
    """ResNet-9 for 32x32 images (6.6 M parameters), a classic fast CIFAR-10 model."""
    return nn.Sequential(
        conv_bn(3, 64),                          # 32x32
        conv_bn(64, 128), nn.MaxPool2d(2),       # 16x16
        Residual(128),
        conv_bn(128, 256), nn.MaxPool2d(2),      # 8x8
        conv_bn(256, 512), nn.MaxPool2d(2),      # 4x4
        Residual(512),
        nn.AdaptiveMaxPool2d(1), nn.Flatten(),
        nn.Linear(512, 10),  # 10 classes
    )


@torch.no_grad()  # no gradients needed: faster, less memory
def evaluate(model, loader, device):
    """Accuracy (in %) of model on all images in loader."""
    model.eval()  # BatchNorm uses its running statistics, not the batch's
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        correct += (model(x).argmax(dim=1) == y).sum().item()
        total += len(y)
    model.train()
    return 100 * correct / total
