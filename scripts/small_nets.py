"""Published small networks below 270k parameters that torchvision and timm do not provide.

mobilenetv1_025: MobileNetV1 with width 0.25 (Howard et al., 2017), the smallest published width.
shufflenet_v2_x0_25: ShuffleNetV2 (Ma et al., 2018) narrowed below its smallest published width of 0.5;
the stage widths and the last convolution of the 0.5x network are halved, the stem keeps 24 channels.
"""
from torch import nn
from torchvision.models.shufflenetv2 import ShuffleNetV2


class MobileNetV1(nn.Module):
    LAYERS = ((64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), (512, 1), (512, 1), (512, 1),
              (512, 1), (512, 1), (1024, 2), (1024, 1))

    def __init__(self, width, num_classes):
        super().__init__()
        c = int(32 * width)
        layers = [nn.Conv2d(3, c, 3, 2, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True)]
        for planes, stride in self.LAYERS:
            o = int(planes * width)
            layers += [nn.Conv2d(c, c, 3, stride, 1, groups=c, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                       nn.Conv2d(c, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]
            c = o
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(c, num_classes)

    def forward(self, x):
        return self.fc(self.features(x).mean(dim=(2, 3)))  # deterministic global average pooling


MODELS = {
    "mobilenetv1_025": lambda classes: MobileNetV1(0.25, classes),
    "shufflenet_v2_x0_25": lambda classes: ShuffleNetV2([4, 8, 4], [24, 24, 48, 96, 512], num_classes=classes),
}


def small_net(name, num_classes):
    if name not in MODELS:
        raise ValueError(f"small model must be one of {sorted(MODELS)}")
    return MODELS[name](num_classes)
