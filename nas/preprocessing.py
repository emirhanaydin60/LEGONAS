"""Shared, explicitly configured image resize operations."""

from torchvision import transforms


def resize(config):
    name = config.get("interpolation", "bicubic" if config["name"] == "cifar10" else "bilinear")
    modes = {"bilinear": transforms.InterpolationMode.BILINEAR,
             "bicubic": transforms.InterpolationMode.BICUBIC}
    if name not in modes:
        raise ValueError(f"Unsupported interpolation: {name}")
    if config["name"] == "cifar10" and name != "bicubic":
        raise ValueError("CIFAR-10 requires bicubic interpolation")
    return transforms.Resize((224, 224), interpolation=modes[name], antialias=True)
