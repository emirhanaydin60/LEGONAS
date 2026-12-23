"""CIFAR ResNet-20/32/56 (He et al., 2016, Sec. 4.2) as a classic small-model baseline.

Architecture as in the paper: 3x3 conv with
16 channels, three stages of n basic blocks with 16/32/64 channels (stride 2 at stages 2
and 3), option A shortcuts (identity, stride-2 subsampling and zero padding of channels),
global average pooling and a linear classifier; depth = 6n + 2. Parameter counts:
ResNet-20 0.27M, ResNet-32 0.46M, ResNet-56 0.85M. It is trained here with the same
recipe and 224x224 inputs as every other model, so it is not the 32x32 setting of the paper.
"""

import torch
from torch import nn
from torch.nn import functional as F

DEPTHS = {8: 1, 14: 2, 20: 3, 32: 5, 56: 9}


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.stride, self.pad = stride, planes - in_planes

    def shortcut(self, x):
        if self.stride == 1 and self.pad == 0:
            return x
        x = x[:, :, ::self.stride, ::self.stride]
        return F.pad(x, (0, 0, 0, 0, self.pad // 2, self.pad - self.pad // 2))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class CifarResNet(nn.Module):
    def __init__(self, depth, num_classes):
        super().__init__()
        if depth not in DEPTHS:
            raise ValueError(f"CIFAR ResNet depth must be one of {sorted(DEPTHS)}")
        n = DEPTHS[depth]
        self.conv = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn = nn.BatchNorm2d(16)
        layers, in_planes = [], 16
        for planes, stride in ((16, 1), (32, 2), (64, 2)):
            for index in range(n):
                layers.append(BasicBlock(in_planes, planes, stride if index == 0 else 1))
                in_planes = planes
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(64, num_classes)
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(module.weight)

    def forward(self, x):
        x = self.layers(F.relu(self.bn(self.conv(x))))
        return self.head(x.mean(dim=(2, 3)))  # deterministic global average pooling


def cifar_resnet(depth, num_classes):
    return CifarResNet(int(depth), num_classes)


if __name__ == "__main__":
    for depth in DEPTHS:
        model = cifar_resnet(depth, 10)
        print(depth, sum(p.numel() for p in model.parameters()), model(torch.zeros(1, 3, 224, 224)).shape)
