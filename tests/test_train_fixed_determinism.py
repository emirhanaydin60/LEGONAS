import sys
from pathlib import Path

import pytest
import torch
from torchvision import models as tvm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_fixed  # noqa: E402

NAMES = ["resnet18", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0",
         "shufflenet_v2_x1_0", "regnet_y_400mf"]


@pytest.mark.parametrize("name", NAMES)
def test_torchvision_baselines_have_no_adaptive_pooling_and_same_output(name):
    torch.manual_seed(0)
    original = getattr(tvm, name)(weights=None, num_classes=10).eval()
    reference_state = {k: v.clone() for k, v in original.state_dict().items()}
    inputs = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        expected = original(inputs)
    backbone = getattr(tvm, name)(weights=None, num_classes=10)
    backbone.load_state_dict(reference_state)
    wrapped = train_fixed.TorchvisionClassifier(backbone, 10).eval()
    assert not any(isinstance(m, torch.nn.AdaptiveAvgPool2d) for m in wrapped.modules())
    with torch.no_grad():
        actual = wrapped(inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert wrapped.head.out_features == 10


@pytest.mark.parametrize("name", train_fixed.TIMM_MODELS)
def test_timm_baselines_are_deterministic_safe_and_unchanged(name, monkeypatch):
    timm = pytest.importorskip("timm")
    torch.manual_seed(0)
    original = timm.create_model(name, pretrained=False, num_classes=10).eval()
    state = {k: v.clone() for k, v in original.state_dict().items()}
    inputs = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        expected = original(inputs)
    backbone = timm.create_model(name, pretrained=False, num_classes=10)
    backbone.load_state_dict(state)
    wrapped = train_fixed.TorchvisionClassifier(backbone, 10).eval()
    assert not any(isinstance(m, torch.nn.AdaptiveAvgPool2d) for m in wrapped.modules())

    def forbidden(*args, **kwargs):
        raise AssertionError("functional adaptive_avg_pool2d is non-deterministic on CUDA")

    monkeypatch.setattr(torch.nn.functional, "adaptive_avg_pool2d", forbidden)
    with torch.no_grad():
        actual = wrapped(inputs)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert wrapped.head.out_features == 10
    config = {"dataset": {"num_classes": 10}}
    assert isinstance(train_fixed._load_model(f"timm:{name}", config), train_fixed.TorchvisionClassifier)
