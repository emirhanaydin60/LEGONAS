"""Compact NAS blocks adapted to the repository's fixed stage contract."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def conv_bn(cin, cout, kernel, stride=1, groups=1, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, dilation * (kernel // 2),
                  groups=groups, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
    )


def conv_bn_act(cin, cout, kernel, stride=1, groups=1, activation=nn.SiLU):
    return nn.Sequential(conv_bn(cin, cout, kernel, stride, groups), activation())


class SpatialMean(nn.Module):
    def forward(self, x):
        return x.mean(dim=(-2, -1), keepdim=True)


class PartialConv3x3(nn.Module):
    """Apply a dense 3x3 convolution to one channel slice and bypass the rest."""

    def __init__(self, channels):
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 4:
            raise ValueError("PConv requires at least four channels")
        self.channels = channels
        self.active_channels = channels // 4
        self.conv = nn.Conv2d(self.active_channels, self.active_channels, 3,
                              padding=1, groups=1, bias=False)
        self.norm = nn.BatchNorm2d(self.active_channels)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"PConv expected {self.channels} channels, got {tuple(x.shape)}")
        active, bypass = torch.split(
            x, (self.active_channels, self.channels - self.active_channels), dim=1)
        return torch.cat((self.norm(self.conv(active)), bypass), dim=1)


def transition(cin, cout, stride):
    return nn.Identity() if cin == cout and stride == 1 else conv_bn_act(cin, cout, 1, stride)


class RepConvBN(nn.Module):
    """Fuse one dense kernel and nested dilated 3x3 BN branches for inference."""

    def __init__(self, channels_in, channels_out, kernel_size=7, stride=1, groups=1):
        super().__init__()
        if (isinstance(kernel_size, bool) or not isinstance(kernel_size, int)
                or kernel_size < 3 or kernel_size % 2 == 0):
            raise ValueError("Reparameterizable kernels must be odd and at least 3")
        if (isinstance(channels_in, bool) or not isinstance(channels_in, int)
                or isinstance(channels_out, bool) or not isinstance(channels_out, int)
                or isinstance(groups, bool) or not isinstance(groups, int) or groups < 1
                or isinstance(stride, bool) or not isinstance(stride, int) or stride < 1
                or channels_in < 1 or channels_out < 1
                or channels_in % groups or channels_out % groups):
            raise ValueError("Invalid grouped reparameterizable convolution")
        self.channels_in = channels_in
        self.channels_out = channels_out
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.large = nn.Sequential(
            nn.Conv2d(channels_in, channels_out, kernel_size, stride,
                      kernel_size // 2, groups=groups, bias=False),
            nn.BatchNorm2d(channels_out),
        )
        self.dilation_rates = tuple(range(1, (kernel_size - 1) // 2 + 1))
        self.dilated = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels_in, channels_out, 3, stride, dilation,
                          dilation=dilation, groups=groups, bias=False),
                nn.BatchNorm2d(channels_out),
            )
            for dilation in self.dilation_rates
        )
        self.reparam = None

    def train(self, mode=True):
        if self.reparam is not None and mode:
            raise RuntimeError("A reparameterized RepConvBN is inference-only")
        return super().train(mode)

    def forward(self, x):
        if self.reparam is not None:
            return self.reparam(x)
        result = self.large(x)
        for branch in self.dilated:
            result = result + branch(x)
        return result

    @staticmethod
    def _fuse(branch):
        conv, norm = branch
        scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
        weight = conv.weight * scale.reshape(-1, 1, 1, 1)
        bias = norm.bias - norm.running_mean * scale
        return weight, bias

    def reparameterize(self):
        if self.reparam is not None:
            return
        if self.training:
            raise RuntimeError("Reparameterization requires evaluation mode")
        fused_weight, fused_bias = self._fuse(self.large)
        fused_weight = fused_weight.clone()
        fused_bias = fused_bias.clone()
        center = self.kernel_size // 2
        for dilation, branch in zip(self.dilation_rates, self.dilated):
            branch_weight, branch_bias = self._fuse(branch)
            for row in range(3):
                for column in range(3):
                    target_row = center + (row - 1) * dilation
                    target_column = center + (column - 1) * dilation
                    fused_weight[:, :, target_row, target_column] += branch_weight[:, :, row, column]
            fused_bias += branch_bias
        fused = nn.Conv2d(self.channels_in, self.channels_out, self.kernel_size,
                          self.stride, self.kernel_size // 2, groups=self.groups,
                          bias=True).to(device=fused_weight.device, dtype=fused_weight.dtype)
        with torch.no_grad():
            fused.weight.copy_(fused_weight)
            fused.bias.copy_(fused_bias)
        fused.eval()
        self.reparam = fused
        self.large = None
        self.dilated = None


class InceptionStem(nn.Module):
    def __init__(self, channels):
        super().__init__()
        mid = max(8, channels // 2)
        first = conv_bn_act(3, mid, 3, 2)
        sizes = (channels // 3, channels // 3, channels - 2 * (channels // 3))
        if min(sizes) < 1:
            raise ValueError("Inception stem requires at least three output channels")
        self.first = first
        self.branches = nn.ModuleList((
            conv_bn_act(mid, sizes[0], 3, 2),
            conv_bn_act(mid, sizes[1], 5, 2),
            nn.Sequential(nn.MaxPool2d(3, 2, 1), conv_bn_act(mid, sizes[2], 1)),
        ))

    def forward(self, x):
        x = self.first(x)
        return torch.cat([branch(x) for branch in self.branches], dim=1)


class FasterNetStem(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.first = conv_bn_act(3, channels, 3, 2)
        self.partial = PartialConv3x3(channels)
        self.activation = nn.GELU()
        self.downsample = conv_bn_act(channels, channels, 3, 2, groups=channels)
        self.project = conv_bn_act(channels, channels, 1)

    def forward(self, x):
        x = self.first(x)
        x = self.activation(self.partial(x))
        return self.project(self.downsample(x))


class RepViTStem(nn.Module):
    def __init__(self, channels):
        super().__init__()
        mid = max(8, channels // 2)
        self.first = conv_bn_act(3, mid, 3, 2)
        self.reparam = RepConvBN(mid, channels, 3, stride=2)
        self.project = conv_bn_act(channels, channels, 1)

    def forward(self, x):
        return self.project(self.reparam(self.first(x)))


class MobileNetV4Stem(nn.Module):
    def __init__(self, channels, expansion_ratio=4):
        super().__init__()
        mid = max(8, channels // 2)
        hidden = mid * expansion_ratio
        self.first = conv_bn_act(3, mid, 3, 2)
        self.mobile = nn.Sequential(
            conv_bn_act(mid, mid, 3, groups=mid),
            conv_bn_act(mid, hidden, 1),
            conv_bn_act(hidden, hidden, 3, 2, groups=hidden),
            conv_bn_act(hidden, channels, 1),
        )

    def forward(self, x):
        return self.mobile(self.first(x))


class UniRepLKStem(nn.Module):
    def __init__(self, channels, large_kernel_size=7):
        super().__init__()
        self.first = conv_bn_act(3, channels, 3, 2)
        self.large = RepConvBN(channels, channels, large_kernel_size,
                               stride=2, groups=channels)
        self.project = conv_bn_act(channels, channels, 1)

    def forward(self, x):
        return self.project(self.large(self.first(x)))


class AdvancedStem(nn.Module):
    def __init__(self, kind, channels, expansion_ratio=4, large_kernel_size=7):
        super().__init__()
        if kind == "inception":
            self.layers = InceptionStem(channels)
        elif kind == "fasternet":
            self.layers = FasterNetStem(channels)
        elif kind == "repvit":
            self.layers = RepViTStem(channels)
        elif kind == "mobilenetv4":
            self.layers = MobileNetV4Stem(channels, expansion_ratio)
        elif kind == "unireplknet":
            self.layers = UniRepLKStem(channels, large_kernel_size)
        else:
            raise ValueError(f"Unknown advanced stem: {kind}")

    def forward(self, x):
        return self.layers(x)


class ResNeStBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.radix = 2
        self.conv = nn.Sequential(
            nn.Conv2d(cin, cout * self.radix, 3, stride, 1, bias=False),
            nn.BatchNorm2d(cout * self.radix),
            nn.ReLU(inplace=False),
        )
        hidden = max(8, cout // 4)
        self.attention = nn.Sequential(nn.Conv2d(cout, hidden, 1), nn.ReLU(inplace=False),
                                       nn.Conv2d(hidden, cout * self.radix, 1))
        self.skip = transition(cin, cout, stride)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        splits = self.conv(x).chunk(self.radix, dim=1)
        aggregate = sum(splits)
        attention = aggregate.mean(dim=(-2, -1), keepdim=True)
        attention = self.attention(attention).reshape(
            x.shape[0], self.radix, -1, 1, 1).softmax(dim=1)
        return self.act(sum(part * attention[:, index]
                            for index, part in enumerate(splits)) + self.skip(x))


class FusedMBConv(nn.Module):
    def __init__(self, cin, cout, stride, expansion_ratio=4):
        super().__init__()
        hidden = max(cout, int(cin * expansion_ratio))
        self.body = nn.Sequential(conv_bn_act(cin, hidden, 3, stride),
                                  conv_bn(hidden, cout, 1))
        self.skip = cin == cout and stride == 1
        self.act = nn.SiLU()

    def forward(self, x):
        y = self.body(x)
        return self.act(x + y) if self.skip else self.act(y)


class ConvNeXtV2Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.transition = transition(cin, cout, stride)
        self.depthwise = nn.Conv2d(cout, cout, 7, padding=3, groups=cout)
        self.norm = nn.LayerNorm(cout)
        self.expand = nn.Linear(cout, 4 * cout)
        self.grn = GlobalResponseNorm(4 * cout)
        self.project = nn.Linear(4 * cout, cout)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.transition(x)
        y = self.depthwise(x).permute(0, 2, 3, 1)
        y = self.grn(self.act(self.expand(self.norm(y))))
        y = self.project(y).permute(0, 3, 1, 2)
        return x + y


class GlobalResponseNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, channels))

    def forward(self, x):
        response = torch.linalg.vector_norm(x, ord=2, dim=(1, 2), keepdim=True)
        normalized = response / (response.mean(dim=-1, keepdim=True) + 1e-6)
        return x + self.gamma * (x * normalized) + self.beta


class FasterNetBlock(nn.Module):
    def __init__(self, cin, cout, stride, expansion_ratio=4):
        super().__init__()
        self.transition = transition(cin, cout, stride)
        self.partial = PartialConv3x3(cout)
        hidden = cout * expansion_ratio
        self.mlp = nn.Sequential(nn.Conv2d(cout, hidden, 1), nn.GELU(),
                                 nn.Conv2d(hidden, cout, 1))

    def forward(self, x):
        x = self.transition(x)
        x = self.partial(x)
        return x + self.mlp(x)


class RepViTBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.transition = transition(cin, cout, stride)
        self.depthwise = RepConvBN(cout, cout, 3, groups=cout)
        self.mlp = nn.Sequential(conv_bn_act(cout, cout * 2, 1),
                                 conv_bn(cout * 2, cout, 1))

    def forward(self, x):
        x = self.transition(x)
        return x + self.mlp(self.depthwise(x))


class UniRepLKBlock(nn.Module):
    def __init__(self, cin, cout, stride, expansion_ratio=4, large_kernel_size=7):
        super().__init__()
        self.transition = transition(cin, cout, stride)
        self.large = RepConvBN(cout, cout, large_kernel_size, groups=cout)
        hidden = cout * expansion_ratio
        self.mlp = nn.Sequential(nn.Conv2d(cout, hidden, 1), nn.GELU(),
                                 nn.Conv2d(hidden, cout, 1))
        self.scale = nn.Parameter(torch.ones(1, cout, 1, 1) * 1e-6)

    def forward(self, x):
        x = self.transition(x)
        return x + self.scale * self.mlp(self.large(x))


class MobileNetV4UIB(nn.Module):
    def __init__(self, cin, cout, stride, expansion_ratio=4, uib_start_dw=True,
                 uib_middle_dw=True, uib_end_dw=False):
        super().__init__()
        if (isinstance(cin, bool) or not isinstance(cin, int) or cin < 1
                or isinstance(cout, bool) or not isinstance(cout, int) or cout < 1
                or isinstance(stride, bool) or not isinstance(stride, int) or stride < 1
                or isinstance(expansion_ratio, bool) or not isinstance(expansion_ratio, int)
                or expansion_ratio < 1):
            raise ValueError("UIB requires positive channels, stride, and expansion_ratio")
        if any(type(value) is not bool
               for value in (uib_start_dw, uib_middle_dw, uib_end_dw)):
            raise ValueError("UIB depthwise placement options must be booleans")
        hidden = max(cout, int(cin * expansion_ratio))
        self.transition = transition(cin, cout, stride)
        self.start_dw = (conv_bn_act(cout, cout, 3, groups=cout)
                         if uib_start_dw else nn.Identity())
        self.expand = conv_bn_act(cout, hidden, 1)
        self.middle_dw = (conv_bn_act(hidden, hidden, 5, groups=hidden)
                          if uib_middle_dw else nn.Identity())
        self.project = conv_bn(hidden, cout, 1)
        self.end_dw = (conv_bn_act(cout, cout, 3, groups=cout)
                       if uib_end_dw else nn.Identity())

    def forward(self, x):
        x = self.transition(x)
        y = self.project(self.middle_dw(self.expand(self.start_dw(x))))
        return x + self.end_dw(y)


class MobileNetV4MQA(nn.Module):
    def __init__(self, cin, cout, stride, attention_heads=4):
        super().__init__()
        if (isinstance(cin, bool) or not isinstance(cin, int) or cin < 1
                or isinstance(cout, bool) or not isinstance(cout, int) or cout < 1
                or isinstance(stride, bool) or not isinstance(stride, int) or stride < 1
                or isinstance(attention_heads, bool) or not isinstance(attention_heads, int)
                or attention_heads < 1):
            raise ValueError("MQA requires positive output channels and attention_heads")
        self.transition = transition(cin, cout, stride)
        self.local = conv_bn_act(cout, cout, 3, groups=cout)
        self.heads = min(attention_heads, cout)
        while cout % self.heads:
            self.heads -= 1
        self.head_dim = cout // self.heads
        self.query = nn.Conv2d(cout, cout, 1, bias=False)
        self.key = nn.Conv2d(cout, self.head_dim, 1, bias=False)
        self.value = nn.Conv2d(cout, self.head_dim, 1, bias=False)
        self.project = nn.Conv2d(cout, cout, 1, bias=False)

    def forward(self, x):
        x = self.transition(x)
        local = self.local(x)
        batch, channels, height, width = local.shape
        query = self.query(local).reshape(
            batch, self.heads, self.head_dim, height * width).transpose(-1, -2)
        pooled_height, pooled_width = min(7, height), min(7, width)
        if height % pooled_height or width % pooled_width:
            raise ValueError("MobileNetV4 MQA requires stage sizes divisible by its pooled grid")
        pooled = F.avg_pool2d(
            local, (height // pooled_height, width // pooled_width),
            (height // pooled_height, width // pooled_width))
        tokens = pooled.shape[-2] * pooled.shape[-1]
        key = self.key(pooled).reshape(batch, 1, self.head_dim, tokens)
        value = self.value(pooled).reshape(batch, 1, self.head_dim, tokens).transpose(-1, -2)
        attention = (query @ key) / math.sqrt(self.head_dim)
        attended = attention.softmax(dim=-1) @ value
        attended = attended.transpose(-1, -2).reshape(batch, channels, height, width)
        return local + self.project(attended)


class GhostModule(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        intrinsic = (cout + 1) // 2
        self.primary = conv_bn_act(cin, intrinsic, 1)
        self.cheap = conv_bn_act(intrinsic, intrinsic, 3, groups=intrinsic)
        self.cout = cout

    def forward(self, x):
        primary = self.primary(x)
        return torch.cat((primary, self.cheap(primary)), dim=1)[:, :self.cout]


class GhostBottleneck(nn.Module):
    def __init__(self, cin, cout, stride, expansion_ratio=2):
        super().__init__()
        hidden = max(cout, int(cin * expansion_ratio))
        self.expand = GhostModule(cin, hidden)
        self.depthwise = conv_bn_act(hidden, hidden, 3, stride, groups=hidden)
        self.se = SqueezeExcite(hidden, max(1, hidden // 4))
        self.project = GhostModule(hidden, cout)
        self.skip = transition(cin, cout, stride)
        self.act = nn.SiLU()

    def forward(self, x):
        y = self.project(self.se(self.depthwise(self.expand(x))))
        return self.act(y + self.skip(x))


# Historical identifier retained only so old genome metadata remains readable.
RepGhostBlock = GhostBottleneck


class SqueezeExcite(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.layers = nn.Sequential(SpatialMean(),
                                    nn.Conv2d(channels, hidden, 1), nn.SiLU(),
                                    nn.Conv2d(hidden, channels, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.layers(x)


class ShuffleNetV2Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        if cout < 2 or cout % 2:
            raise ValueError("ShuffleNetV2 output channels must be even")
        half = cout // 2
        if stride == 1 and cin == cout:
            self.branch1 = nn.Identity()
            branch_input = cin - half
        else:
            self.branch1 = nn.Sequential(
                conv_bn(cin, cin, 3, stride, groups=cin),
                conv_bn_act(cin, half, 1),
            )
            branch_input = cin
        self.branch2 = nn.Sequential(
            conv_bn_act(branch_input, half, 1),
            conv_bn(half, half, 3, stride, groups=half),
            conv_bn_act(half, half, 1),
        )
        self.stride = stride
        self.cin = cin
        self.cout = cout

    def forward(self, x):
        if self.stride == 1 and self.cin == self.cout:
            first, second = x.chunk(2, dim=1)
            x = torch.cat((first, self.branch2(second)), dim=1)
        else:
            x = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        batch, channels, height, width = x.shape
        return x.reshape(batch, 2, channels // 2, height, width).transpose(1, 2).reshape(
            batch, channels, height, width)


class MixNetBlock(nn.Module):
    def __init__(self, cin, cout, stride, expansion_ratio=2):
        super().__init__()
        self.transition = transition(cin, cout, stride)
        base, remainder = divmod(cout, 3)
        self.splits = (base + (remainder > 0), base + (remainder > 1), base)
        self.mixed = nn.ModuleList(
            conv_bn(size, size, kernel, groups=size)
            for size, kernel in zip(self.splits, (3, 5, 7)))
        self.project = nn.Sequential(conv_bn_act(cout, cout * expansion_ratio, 1),
                                     conv_bn(cout * expansion_ratio, cout, 1))

    def forward(self, x):
        x = self.transition(x)
        parts = x.split(self.splits, dim=1)
        mixed = torch.cat([layer(part) for layer, part in zip(self.mixed, parts)], dim=1)
        return x + self.project(mixed)


class PPLCNetV2Block(nn.Module):
    def __init__(self, cin, cout, stride, large_kernel_size=5):
        super().__init__()
        self.transition = transition(cin, cout, stride)
        self.depthwise = RepConvBN(cout, cout, large_kernel_size, groups=cout)
        self.se = SqueezeExcite(cout, max(1, cout // 4))
        self.project = nn.Sequential(conv_bn_act(cout, cout, 1),
                                     conv_bn(cout, cout, 1))

    def forward(self, x):
        x = self.transition(x)
        return x + self.project(self.se(self.depthwise(x)))


def build_advanced_block(name, cin, cout, stride, options):
    classes = {
        "resnest": ResNeStBlock,
        "fused_mbconv": FusedMBConv,
        "convnextv2": ConvNeXtV2Block,
        "fasternet": FasterNetBlock,
        "repvit": RepViTBlock,
        "unireplknet": UniRepLKBlock,
        "mobilenetv4_uib": MobileNetV4UIB,
        "mobilenetv4_mqa": MobileNetV4MQA,
        "ghost_bottleneck": GhostBottleneck,
        "shufflenetv2": ShuffleNetV2Block,
        "mixnet": MixNetBlock,
        "pplcnetv2": PPLCNetV2Block,
    }
    if name not in classes:
        raise ValueError(f"Unknown advanced block: {name}")
    accepted = {
        "fused_mbconv": ("expansion_ratio",),
        "fasternet": ("expansion_ratio",),
        "unireplknet": ("expansion_ratio", "large_kernel_size"),
        "mobilenetv4_uib": ("expansion_ratio", "uib_start_dw",
                            "uib_middle_dw", "uib_end_dw"),
        "mobilenetv4_mqa": ("attention_heads",),
        "ghost_bottleneck": ("expansion_ratio",),
        "mixnet": ("expansion_ratio",),
        "pplcnetv2": ("large_kernel_size",),
    }.get(name, ())
    return classes[name](cin, cout, stride, **{key: options[key] for key in accepted})


def reparameterize_model(model):
    if model.training:
        raise RuntimeError("Model reparameterization requires evaluation mode")
    rep_modules = [module for module in tuple(model.modules())
                   if isinstance(module, RepConvBN)]
    for module in rep_modules:
        module.reparameterize()
    if rep_modules:
        model._reparameterized_inference_only = True
    return model
