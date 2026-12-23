"""Small independently implemented CNN building blocks."""

import torch
from torch import nn

from .advanced_blocks import (
    AdvancedStem, ConvNeXtV2Block, FasterNetBlock, FusedMBConv, GhostBottleneck,
    InceptionStem, MixNetBlock, MobileNetV4MQA, MobileNetV4Stem, MobileNetV4UIB,
    PPLCNetV2Block, RepViTBlock, ResNeStBlock, ShuffleNetV2Block, UniRepLKBlock,
    RepConvBN, SpatialMean, UniRepLKStem, FasterNetStem, RepViTStem, build_advanced_block,
    reparameterize_model,
)
from .search_space import Genome, SEARCH_SPACE_VERSION


MODEL_IMPLEMENTATION_VERSION = "2"
DEFAULT_MODEL_CONFIG = {
    "widths": [32, 64, 128, 256],
    "expansion_ratio": 4,
    "large_kernel_size": 7,
    "attention_heads": 4,
    "classifier_dropout": 0.0,
    "uib_start_dw": True,
    "uib_middle_dw": True,
    "uib_end_dw": False,
}
ADVANCED_BLOCKS = {
    "resnest", "fused_mbconv", "convnextv2", "fasternet", "repvit",
    "unireplknet", "mobilenetv4_uib", "mobilenetv4_mqa", "ghost_bottleneck",
    "shufflenetv2", "mixnet", "pplcnetv2",
}
LEGACY_BLOCKS = {"separable", "dense", "repghost"}


def conv_bn(cin, cout, kernel, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(cout),
    )


class Stem(nn.Module):
    def __init__(self, kind, channels, options=None):
        super().__init__()
        options = options or DEFAULT_MODEL_CONFIG
        if kind == "resnet":
            self.layers = nn.Sequential(conv_bn(3, channels, 7, 2), nn.ReLU(),
                                        nn.MaxPool2d(3, 2, 1))
        elif kind == "patchify":
            self.layers = nn.Sequential(nn.Conv2d(3, channels, 4, 4),
                                        nn.GroupNorm(1, channels))
        elif kind == "light":
            self.layers = nn.Sequential(conv_bn(3, channels, 3, 2), nn.SiLU(),
                                        conv_bn(channels, channels, 3, 2, channels),
                                        nn.SiLU(), conv_bn(channels, channels, 1),
                                        nn.SiLU())
        elif kind in {"inception", "fasternet", "repvit", "mobilenetv4", "unireplknet"}:
            self.layers = AdvancedStem(kind, channels, options["expansion_ratio"],
                                       options["large_kernel_size"])
        else:
            raise ValueError(f"Unknown stem: {kind}")

    def forward(self, x):
        return self.layers(x)


class Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(conv_bn(cin, cout, 3, stride), nn.ReLU(),
                                  conv_bn(cout, cout, 3))
        self.skip = (nn.Identity() if cin == cout and stride == 1
                     else conv_bn(cin, cout, 1, stride))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class ConvNeXtBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.transition = (nn.Identity() if cin == cout and stride == 1 else
                           nn.Sequential(nn.Conv2d(cin, cout, 1, stride),
                                         nn.GroupNorm(1, cout)))
        self.depthwise = nn.Conv2d(cout, cout, 7, padding=3, groups=cout)
        self.norm = nn.LayerNorm(cout)
        self.expand = nn.Linear(cout, 4 * cout)
        self.project = nn.Linear(4 * cout, cout)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.transition(x)
        y = self.depthwise(x).permute(0, 2, 3, 1)
        y = self.project(self.act(self.expand(self.norm(y))))
        return x + y.permute(0, 3, 1, 2)


class SqueezeExcite(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.layers = nn.Sequential(SpatialMean(),
                                    nn.Conv2d(channels, hidden, 1), nn.SiLU(),
                                    nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.layers(x)


class MBConv(nn.Module):
    def __init__(self, cin, cout, stride, expansion_ratio=4):
        super().__init__()
        hidden = max(cout, int(cin * expansion_ratio))
        self.body = nn.Sequential(conv_bn(cin, hidden, 1), nn.SiLU(),
                                  conv_bn(hidden, hidden, 3, stride, hidden), nn.SiLU(),
                                  SqueezeExcite(hidden, max(1, cin // 4)),
                                  conv_bn(hidden, cout, 1))
        self.skip = cin == cout and stride == 1

    def forward(self, x):
        y = self.body(x)
        return x + y if self.skip else y


class Separable(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.body = nn.Sequential(conv_bn(cin, cin, 3, stride, cin), nn.ReLU(),
                                  conv_bn(cin, cout, 1), nn.ReLU())

    def forward(self, x):
        return self.body(x)


class RegNetBlock(nn.Module):
    """Fixed-width grouped bottleneck inspired by RegNet's block design."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        if cout % 16:
            raise ValueError("RegNet block width must be divisible by 16")
        self.body = nn.Sequential(conv_bn(cin, cout, 1), nn.ReLU(),
                                  conv_bn(cout, cout, 3, stride, cout // 16), nn.ReLU(),
                                  conv_bn(cout, cout, 1))
        self.skip = (nn.Identity() if cin == cout and stride == 1
                     else conv_bn(cin, cout, 1, stride))
        self.act = nn.ReLU()

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class DenseBlock(nn.Module):
    """Two dense connections followed by channel compression."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        growth = min(32, cout // 2)
        self.transition = (nn.AvgPool2d(stride, stride, ceil_mode=True)
                           if stride > 1 else nn.Identity())
        self.layers = nn.ModuleList(
            nn.Sequential(conv_bn(cin + i * growth, 4 * growth, 1), nn.ReLU(),
                          conv_bn(4 * growth, growth, 3), nn.ReLU())
            for i in range(2))
        self.project = conv_bn(cin + 2 * growth, cout, 1)

    def forward(self, x):
        features = [self.transition(x)]
        for layer in self.layers:
            features.append(layer(torch.cat(features, dim=1)))
        return self.project(torch.cat(features, dim=1))


BLOCKS = {"residual": Residual, "convnext": ConvNeXtBlock,
          "mbconv": MBConv, "separable": Separable,
          "regnet": RegNetBlock, "dense": DenseBlock,
          "resnest": ResNeStBlock, "fused_mbconv": FusedMBConv,
          "convnextv2": ConvNeXtV2Block, "fasternet": FasterNetBlock,
          "repvit": RepViTBlock, "unireplknet": UniRepLKBlock,
          "mobilenetv4_uib": MobileNetV4UIB, "mobilenetv4_mqa": MobileNetV4MQA,
          "ghost_bottleneck": GhostBottleneck, "repghost": GhostBottleneck,
          "shufflenetv2": ShuffleNetV2Block,
          "mixnet": MixNetBlock, "pplcnetv2": PPLCNetV2Block}


def resolve_model_config(config=None):
    result = {**DEFAULT_MODEL_CONFIG, **(config or {})}
    if set(result) != set(DEFAULT_MODEL_CONFIG):
        raise ValueError(f"model settings must be exactly {tuple(DEFAULT_MODEL_CONFIG)}")
    widths = result["widths"]
    if (not isinstance(widths, (list, tuple)) or len(widths) != 4
            or any(isinstance(value, bool) or not isinstance(value, int)
                   or value < 16 or value % 16 for value in widths)):
        raise ValueError("model.widths must contain four positive multiples of 16")
    for key in ("expansion_ratio", "large_kernel_size", "attention_heads"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"model.{key} must be a positive integer")
    if result["large_kernel_size"] < 3 or result["large_kernel_size"] % 2 == 0:
        raise ValueError("model.large_kernel_size must be odd and at least 3")
    dropout = result["classifier_dropout"]
    if (isinstance(dropout, bool) or not isinstance(dropout, (int, float))
            or not 0 <= dropout < 1):
        raise ValueError("model.classifier_dropout must be in [0, 1)")
    for key in ("uib_start_dw", "uib_middle_dw", "uib_end_dw"):
        if type(result[key]) is not bool:
            raise ValueError(f"model.{key} must be a boolean")
    result["widths"] = list(widths)
    return result


def decode_architecture(genome: Genome, num_classes: int, model_config=None):
    settings = resolve_model_config(model_config)
    widths = settings["widths"]
    resolutions = (56, 28, 14, 7)
    stages = []
    for index, (name, channels) in enumerate(zip(genome.values()[1:], widths)):
        stages.append({
            "family": name,
            "input_channels": widths[index - 1] if index else widths[0],
            "output_channels": channels,
            "input_resolution": resolutions[index - 1] if index else 56,
            "output_resolution": resolutions[index],
            "stride": 1 if index == 0 else 2,
            "block_config": {key: settings[key] for key in
                             ("expansion_ratio", "large_kernel_size", "attention_heads",
                              "uib_start_dw", "uib_middle_dw", "uib_end_dw")},
        })
    return {
        "search_space_version": SEARCH_SPACE_VERSION,
        "model_implementation_version": MODEL_IMPLEMENTATION_VERSION,
        "model_config": settings,
        "genome": dict(zip(("stem", "stage1", "stage2", "stage3", "stage4"), genome.values())),
        "input_shape": [3, 224, 224],
        "stem": {"family": genome.stem, "input_channels": 3,
                 "output_channels": widths[0], "input_resolution": 224,
                 "output_resolution": 56, "block_config": settings},
        "stages": stages,
        "classifier": {"pool": "global_average", "input_features": widths[-1],
                       "num_classes": num_classes,
                       "dropout": settings["classifier_dropout"]},
    }


class HybridClassifier(nn.Module):
    def __init__(self, genome: Genome, num_classes: int, model_config=None):
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        self.genome = genome
        self.model_config = resolve_model_config(model_config)
        widths = self.model_config["widths"]
        self.stem = Stem(genome.stem, widths[0], self.model_config)
        stages = []
        for index, (name, cout) in enumerate(zip(genome.values()[1:], widths)):
            cin = widths[index - 1] if index else widths[0]
            stride = 1 if index == 0 else 2
            if name in ADVANCED_BLOCKS:
                block = build_advanced_block(name, cin, cout, stride, self.model_config)
            elif name == "mbconv":
                block = MBConv(cin, cout, stride, self.model_config["expansion_ratio"])
            elif name in LEGACY_BLOCKS:
                block = BLOCKS[name](cin, cout, stride)
            else:
                block = BLOCKS[name](cin, cout, stride)
            stages.append(block)
        self.stages = nn.ModuleList(stages)
        self.pool = SpatialMean()
        self.dropout = nn.Dropout(self.model_config["classifier_dropout"])
        self.head = nn.Linear(widths[-1], num_classes)

    def train(self, mode=True):
        if mode and (getattr(self, "_reparameterized_inference_only", False)
                     or any(module.reparam is not None
                            for module in self.modules()
                            if isinstance(module, RepConvBN))):
            raise RuntimeError("A reparameterized classifier is inference-only")
        return super().train(mode)

    def forward_features(self, x):
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 224, 224):
            raise ValueError(f"Expected [B, 3, 224, 224], got {tuple(x.shape)}")
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        expected = (self.model_config["widths"][-1], 7, 7)
        if tuple(x.shape[1:]) != expected:
            raise RuntimeError(f"Invalid final feature shape: {tuple(x.shape)}")
        return x

    def forward(self, x):
        return self.head(self.dropout(self.pool(self.forward_features(x)).flatten(1)))

    def switch_to_deploy(self):
        return reparameterize_model(self)


def validate_model(model: HybridClassifier, device="cpu"):
    """Run a shape check without changing the model's device or module modes."""
    parameters = tuple(model.parameters())
    buffers = tuple(model.buffers())
    reference = parameters[0] if parameters else buffers[0] if buffers else None
    original_device = reference.device if reference is not None else torch.device("cpu")
    input_dtype = reference.dtype if reference is not None and reference.is_floating_point() else torch.float32
    training_states = tuple((module, module.training) for module in model.modules())
    try:
        model.to(device)
        model.eval()
        with torch.no_grad():
            input_device = next(iter(model.parameters()), reference)
            target_device = input_device.device if input_device is not None else torch.device(device)
            return tuple(model.forward_features(torch.zeros(
                1, 3, 224, 224, device=target_device, dtype=input_dtype)).shape)
    finally:
        try:
            model.to(original_device)
        finally:
            for module, training in training_states:
                module.training = training
