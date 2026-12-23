"""Strict eager-mode theoretical operation accounting for supported networks."""

import math
from collections import defaultdict

import torch
from torch.utils._python_dispatch import TorchDispatchMode


FLOP_MODEL_VERSION = "3"
CONVENTION = (
    "PyTorch eager inference, float32; convolution/linear MAC=2 FLOPs plus bias; "
    "add/multiply=1, eval batch norm=2 per element, group/layer norm=8 per "
    "element+3 per group, average pooling=kernel elements per output, "
    "SiLU=1 and exact GELU=4 arithmetic FLOPs per element. ReLU/max-pool "
    "comparisons and sigmoid/SiLU/GELU transcendental evaluations are reported "
    "separately as scalar operations, not FLOPs. Softmax, reductions, and "
    "matrix products use eager tensor-size upper-bound estimates. Padding is counted in pooling "
    "upper bounds. Data movement and constant normalization setup are excluded."
)


class OperationCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.component = "other"
        self.flops = defaultdict(int)
        self.scalar_ops = defaultdict(int)
        self.by_operator = defaultdict(lambda: {"flops": 0, "scalar_ops": 0})

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        name = str(func)
        flops, scalar = self.count(name, args, kwargs, output)
        self.flops[self.component] += flops
        self.scalar_ops[self.component] += scalar
        self.by_operator[name]["flops"] += flops
        self.by_operator[name]["scalar_ops"] += scalar
        return output

    @staticmethod
    def count(name, args, kwargs, output):
        n = (output.numel() if isinstance(output, torch.Tensor)
             else sum(item.numel() for item in output))
        if name == "aten.conv2d.default":
            weight = args[1]
            return 2 * n * math.prod(weight.shape[1:]) + (n if len(args) > 2 and args[2] is not None else 0), 0
        if name == "aten.linear.default":
            return 2 * n * args[1].shape[-1] + (n if len(args) > 2 and args[2] is not None else 0), 0
        if name == "aten.batch_norm.default":
            if args[5]:
                raise ValueError("FLOP measurement requires inference-mode batch normalization")
            return 2 * n, 0
        if name in ("aten.group_norm.default", "aten.layer_norm.default"):
            if name == "aten.group_norm.default":
                groups = args[0].shape[0] * args[1]
                weight, bias = args[2], args[3]
            else:
                groups = n // math.prod(args[1])
                weight, bias = args[2], args[3]
            return (6 + (weight is not None) + (bias is not None)) * n + 3 * groups, groups
        if name in ("aten.add.Tensor", "aten.mul.Tensor"):
            return n * (2 if name == "aten.add.Tensor" and kwargs.get("alpha", 1) != 1 else 1), 0
        if name in ("aten.add.Scalar", "aten.sub.Tensor", "aten.sub.Scalar",
                    "aten.mul.Scalar", "aten.div.Tensor", "aten.div.Scalar"):
            return n, 0
        if name == "aten.relu.default":
            return 0, n
        if name == "aten.sigmoid.default":
            return 0, n
        if name == "aten.silu.default":
            return n, n
        if name == "aten.gelu.default":
            approximation = args[1] if len(args) > 1 else kwargs.get("approximate", "none")
            if approximation != "none":
                raise ValueError("Unsupported GELU approximation in FLOP counter")
            return 4 * n, n
        if name in ("aten.softmax.int", "aten._softmax.default"):
            return 5 * n, n
        if name in ("aten.bmm.default", "aten.mm.default", "aten.matmul.default"):
            return 2 * n * args[0].shape[-1], 0
        if name in ("aten.sum.default", "aten.sum.dim_IntList", "aten.mean.default",
                    "aten.mean.dim"):
            return max(0, args[0].numel() - n) + (n if "mean" in name else 0), 0
        if name == "aten.linalg_vector_norm.default":
            return 2 * args[0].numel() + n, n
        if name in ("aten.sqrt.default", "aten.rsqrt.default"):
            return 0, n
        if name in ("aten.avg_pool2d.default", "aten.max_pool2d.default"):
            kernel = args[1]
            size = math.prod(kernel) if isinstance(kernel, (tuple, list)) else kernel ** 2
            return (n * size, 0) if name == "aten.avg_pool2d.default" else (0, n * (size - 1))
        if name == "aten.adaptive_avg_pool2d.default":
            height, width = args[0].shape[-2:]
            oh, ow = output.shape[-2:]
            hsum = sum(math.ceil((i + 1) * height / oh) - math.floor(i * height / oh)
                       for i in range(oh))
            wsum = sum(math.ceil((i + 1) * width / ow) - math.floor(i * width / ow)
                       for i in range(ow))
            return math.prod(output.shape[:-2]) * hsum * wsum, 0
        if name in ("aten.cat.default", "aten.permute.default", "aten.flatten.using_ints",
                    "aten.view.default", "aten.reshape.default", "aten.transpose.int",
                    "aten.unsqueeze.default", "aten.squeeze.dim", "aten.dropout.default",
                    "aten.clone.default", "aten.contiguous.default", "aten.slice.Tensor",
                    "aten.alias.default", "aten.chunk.default",
                    "aten.split_with_sizes.default", "aten.select.int"):
            return 0, 0
        raise ValueError(f"Unsupported operator in FLOP measurement: {name}")
