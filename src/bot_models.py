"""Architektury z notebooków CNN i VGG."""
import torch
from torch import nn
from torch.nn import functional as F


class Net(nn.Module):
    def __init__(self, num_classes):
        super(Net, self).__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5)
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 61 * 61, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x



def vgg_block(inputs, filters):
    return nn.Sequential(
        nn.Conv2d(inputs, filters, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Conv2d(filters, filters, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
    )


class TinyVGG(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.block1 = vgg_block(3, 16)
        self.block2 = vgg_block(16, 32)
        self.fc = nn.Linear(32 * 16 * 16, num_classes)

    def forward(self, x):
        x = self.block1(x)  # 16 kratek 32 × 32
        x = self.block2(x)  # 32 kratki 16 × 16
        x = torch.flatten(x, start_dim=1)
        return self.fc(x)
