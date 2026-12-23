import pytest
import torch

from nas.advanced_blocks import (
    FasterNetBlock,
    FasterNetStem,
    GhostBottleneck,
    MobileNetV4MQA,
    MobileNetV4UIB,
    PartialConv3x3,
    RepConvBN,
    RepGhostBlock,
    reparameterize_model,
)


@pytest.mark.parametrize("channels", [4, 8, 32])
def test_partial_conv_is_dense_on_active_channels_and_bypasses_the_rest(channels):
    module = PartialConv3x3(channels).eval()
    assert module.conv.groups == 1
    assert module.conv.in_channels == module.conv.out_channels == channels // 4
    with torch.no_grad():
        module.conv.weight.zero_()
    x = torch.randn(2, channels, 11, 11)
    output = module(x)
    assert output.shape == x.shape
    assert torch.equal(output[:, module.active_channels:], x[:, module.active_channels:])
    assert torch.equal(output[:, :module.active_channels],
                       torch.zeros_like(output[:, :module.active_channels]))


def test_fasternet_stem_and_block_share_dense_partial_convolution():
    stem = FasterNetStem(32)
    block = FasterNetBlock(32, 64, stride=2)
    assert stem.partial.conv.groups == block.partial.conv.groups == 1
    assert stem.partial.channels == 32
    assert block.partial.channels == 64
    with pytest.raises(ValueError, match="at least four"):
        FasterNetStem(3)
    with pytest.raises(ValueError, match="at least four"):
        FasterNetBlock(32, 3, stride=1)


@pytest.mark.parametrize("kernel_size", [3, 5, 7])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("groups", [1, 8])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_repconvbn_dilated_branches_fuse_to_equivalent_cpu_convolution(
        kernel_size, stride, groups, batch_size):
    channels_in = 8
    channels_out = channels_in if groups == channels_in else 12
    module = RepConvBN(channels_in, channels_out, kernel_size, stride, groups)
    module.train()
    with pytest.raises(RuntimeError, match="evaluation mode"):
        module.reparameterize()
    for _ in range(3):
        module(torch.randn(batch_size, channels_in, 19, 19))
    module.eval()
    x = torch.randn(batch_size, channels_in, 19, 19)
    with torch.inference_mode():
        expected = module(x)
    module.reparameterize()
    deployed_parameters = module.reparam.weight.detach().clone()
    with torch.inference_mode():
        actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    module.reparameterize()
    assert torch.equal(module.reparam.weight, deployed_parameters)
    with pytest.raises(RuntimeError, match="inference-only"):
        module.train()
    module.eval()
    assert module.dilated is None


@pytest.mark.parametrize("resolution", [56, 28, 14, 7])
@pytest.mark.parametrize("stride", [1, 2])
def test_mobilenetv4_mqa_supports_all_stage_resolutions(resolution, stride):
    module = MobileNetV4MQA(32, 64, stride, attention_heads=4).eval()
    x = torch.randn(2, 32, resolution, resolution)
    output = module(x)
    output_resolution = (resolution + stride - 1) // stride
    assert output.shape == (2, 64, output_resolution, output_resolution)
    assert module.heads * module.head_dim == 64
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("variant", [
    (True, True, False), (False, True, False),
    (True, False, False), (True, True, True),
])
@pytest.mark.parametrize("resolution", [56, 28, 14, 7])
def test_mobilenetv4_uib_optional_depthwise_variants(variant, resolution):
    start_dw, middle_dw, end_dw = variant
    module = MobileNetV4UIB(32, 64, 1, 4, start_dw, middle_dw, end_dw).eval()
    output = module(torch.randn(2, 32, resolution, resolution))
    assert output.shape == (2, 64, resolution, resolution)
    assert torch.isfinite(output).all()
    assert isinstance(module.start_dw, torch.nn.Identity) is (not start_dw)
    assert isinstance(module.middle_dw, torch.nn.Identity) is (not middle_dw)
    assert isinstance(module.end_dw, torch.nn.Identity) is (not end_dw)


def test_ghost_bottleneck_is_not_mislabeled_as_reparameterized_repghost():
    assert GhostBottleneck is RepGhostBlock
    module = GhostBottleneck(32, 64, 2).eval()
    assert not any(isinstance(layer, RepConvBN) for layer in module.modules())
    output = module(torch.randn(2, 32, 28, 28))
    assert output.shape == (2, 64, 14, 14)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize(("kernel_size", "stride", "groups"), [(3, 1, 1), (7, 2, 8)])
def test_repconvbn_cuda_fusion_equivalence(kernel_size, stride, groups):
    prior_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    channels = 8
    try:
        module = RepConvBN(channels, channels, kernel_size, stride, groups).cuda().train()
        for _ in range(3):
            module(torch.randn(2, channels, 19, 19, device="cuda"))
        module.eval()
        x = torch.randn(2, channels, 19, 19, device="cuda")
        with torch.inference_mode():
            expected = module(x)
        reparameterize_model(module)
        with torch.inference_mode():
            actual = module(x)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        torch.cuda.synchronize()
    finally:
        torch.backends.cudnn.allow_tf32 = prior_tf32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_repconvbn_cuda_autocast_fusion_equivalence():
    module = RepConvBN(8, 8, 7, stride=1, groups=8).cuda().train()
    for _ in range(3):
        module(torch.randn(2, 8, 19, 19, device="cuda"))
    module.eval()
    x = torch.randn(2, 8, 19, 19, device="cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        expected = module(x)
    reparameterize_model(module)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=3e-3)
    torch.cuda.synchronize()
