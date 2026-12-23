import pytest
import torch

from nas.cache import identities
from nas.models import (
    MODEL_IMPLEMENTATION_VERSION, HybridClassifier, Stem, BLOCKS,
    decode_architecture, validate_model,
)
from nas.search_space import (
    ALL_CHOICES, CHOICES, GENES, Genome, LEGACY_STAGE_CHOICES, STAGE_CHOICES,
    STEM_CHOICES, resolve_choices, validate_genome,
)


@pytest.mark.parametrize("kind", CHOICES[0])
def test_stems(kind):
    stem = Stem(kind, 32).eval()
    x = torch.randn(1, 3, 224, 224, requires_grad=True)
    output = stem(x)
    assert output.shape == (1, 32, 56, 56)
    assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert sum(parameter.numel() for parameter in stem.parameters()) > 0


@pytest.mark.parametrize("kind", list(BLOCKS))
def test_block_contract(kind):
    for resolution in (56, 28, 14, 7):
        for cin, cout, stride in ((32, 32, 1), (32, 64, 2)):
            block = BLOCKS[kind](cin, cout, stride).eval()
            x = torch.randn(1, cin, resolution, resolution, requires_grad=True)
            output = block(x)
            expected = (resolution + stride - 1) // stride
            assert output.shape == (1, cout, expected, expected)
            assert torch.isfinite(output).all()
            output.square().mean().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            assert sum(parameter.numel() for parameter in block.parameters()) > 0
            assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                       for parameter in block.parameters())


@pytest.mark.parametrize("position", [[0, 0, 0, 0, 0], [1, 1, 1, 1, 1],
                                       [.5, .2, .8, .4, .6]])
def test_hybrid_and_genome(position):
    genome = Genome.decode(position)
    assert Genome.decode(genome.encode()) == genome
    model = HybridClassifier(genome, 5)
    assert validate_model(model) == (1, 256, 7, 7)
    model.eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 5)


def test_dense_hybrid():
    genome = Genome("light", "regnet", "mbconv", "dense", "separable")
    assert validate_model(HybridClassifier(genome, 2)) == (1, 256, 7, 7)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        Genome.decode([float("nan")] * 5)
    with pytest.raises(ValueError):
        Genome("unknown", "residual", "residual", "residual", "residual")
    with pytest.raises(ValueError):
        HybridClassifier(Genome.decode([0] * 5), 1)


def test_expanded_search_space_cardinality_and_gene_names():
    assert GENES == ("stem", "stage1", "stage2", "stage3", "stage4")
    assert len(STEM_CHOICES) == 8
    assert len(STAGE_CHOICES) == 16
    assert len(CHOICES) == 5
    assert len(STEM_CHOICES) * len(STAGE_CHOICES) ** 4 == 524_288


def test_representative_complete_genomes_cover_every_block_at_every_stage():
    coverage = [set() for _ in range(5)]
    for index in range(len(STAGE_CHOICES)):
        stem = STEM_CHOICES[index % len(STEM_CHOICES)]
        stages = tuple(STAGE_CHOICES[(index + 4 * position) % len(STAGE_CHOICES)]
                       for position in range(4))
        genome = Genome(stem, *stages)
        coverage[0].add(stem)
        for stage, block in enumerate(stages, start=1):
            coverage[stage].add(block)
        model = HybridClassifier(genome, 10).eval()
        stage_shapes = []
        handles = [module.register_forward_hook(
            lambda _module, _inputs, output: stage_shapes.append(tuple(output.shape[-2:])))
                   for module in model.stages]
        with torch.inference_mode():
            output = model(torch.randn(1, 3, 224, 224))
        for handle in handles:
            handle.remove()
        assert output.shape == (1, 10)
        assert torch.isfinite(output).all()
        assert stage_shapes == [(56, 56), (28, 28), (14, 14), (7, 7)]
    assert coverage[0] == set(STEM_CHOICES)
    assert all(families == set(STAGE_CHOICES) for families in coverage[1:])


def test_reparameterization_preserves_outputs_and_reduces_parameters():
    model = HybridClassifier(
        Genome("unireplknet", "unireplknet", "repvit", "pplcnetv2", "residual"), 3
    )
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        model.train()(x)
    model.eval()
    with torch.inference_mode():
        before = model(x)
    training_parameters = sum(parameter.numel() for parameter in model.parameters())
    model.switch_to_deploy()
    inference_parameters = sum(parameter.numel() for parameter in model.parameters())
    with torch.inference_mode():
        after = model(x)
    assert torch.allclose(before, after, rtol=1e-4, atol=1e-5)
    assert inference_parameters < training_parameters
    with pytest.raises(RuntimeError, match="inference-only"):
        model.train()
    assert not model.training
    assert all(not module.training for module in model.modules())
    model.eval().switch_to_deploy()


def test_deploy_switch_without_reparameterizable_blocks_remains_trainable():
    model = HybridClassifier(
        Genome("light", "residual", "residual", "residual", "residual"), 2
    ).eval()
    model.switch_to_deploy()
    model.train()
    assert model.training


def test_architecture_identity_covers_model_configuration():
    genome = Genome("light", "residual", "residual", "residual", "residual")
    default_architecture = decode_architecture(genome, 10)
    changed_architecture = decode_architecture(
        genome, 10, {"widths": [32, 64, 128, 512]})
    protocol = {"dataset": "cifar10", "seed": 11}
    default_identity = identities(default_architecture, protocol)
    changed_identity = identities(changed_architecture, protocol)
    assert default_identity[0] != changed_identity[0]
    assert default_identity[1] != changed_identity[1]
    changed_uib = decode_architecture(
        genome, 10, {"uib_middle_dw": False})
    assert identities(changed_uib, protocol)[0] != default_identity[0]
    assert MODEL_IMPLEMENTATION_VERSION == "2"


def test_model_config_changes_channels_and_classifier_shape():
    model = HybridClassifier(
        Genome("light", "residual", "residual", "residual", "residual"), 4,
        {"widths": [16, 32, 48, 64]},
    )
    assert validate_model(model) == (1, 64, 7, 7)
    assert model(torch.zeros(1, 3, 224, 224)).shape == (1, 4)


def test_hybrid_classifier_applies_configured_uib_depthwise_placement():
    genome = Genome("light", "mobilenetv4_uib", "residual", "residual", "residual")
    default = HybridClassifier(genome, 2)
    configured = HybridClassifier(genome, 2, {"uib_start_dw": False, "uib_end_dw": True})
    assert isinstance(default.stages[0].start_dw, torch.nn.Sequential)
    assert isinstance(configured.stages[0].start_dw, torch.nn.Identity)
    assert isinstance(configured.stages[0].end_dw, torch.nn.Sequential)


def test_default_genome_encoding_excludes_legacy_but_old_genomes_remain_readable():
    assert CHOICES == ALL_CHOICES
    assert all(not set(options) & set(LEGACY_STAGE_CHOICES) for options in CHOICES[1:])
    active = Genome.decode([.2, .4, .6, .8, .9])
    assert Genome.decode(active.encode()) == active

    legacy = Genome("resnet", "separable", "dense", "repghost", "residual")
    assert legacy.values()[1:4] == ("separable", "dense", "repghost")
    with pytest.raises(ValueError, match="active search space"):
        legacy.encode()
    legacy_repghost = Genome("light", "repghost", "residual", "residual", "residual")
    legacy_model = HybridClassifier(legacy_repghost, 2).eval()
    assert legacy_model.stages[0].__class__.__name__ == "GhostBottleneck"
    legacy_choices = resolve_choices({
        "stem": ["resnet"],
        "stage1": ["separable"],
        "stage2": ["dense"],
        "stage3": ["repghost"],
        "stage4": ["residual"],
    })
    assert Genome.decode(legacy.encode(legacy_choices), legacy_choices) == legacy
    with pytest.raises(ValueError, match="stage1 candidate"):
        validate_genome(legacy)


@pytest.mark.parametrize("position", [[0] * 4, [0] * 6])
def test_genome_decode_rejects_wrong_gene_count(position):
    with pytest.raises(ValueError, match="Expected 5 coordinates"):
        Genome.decode(position)


def test_genome_decode_and_encode_validate_custom_choices():
    genome = Genome("light", "residual", "mbconv", "convnext", "regnet")
    choices = (("light",), ("residual",), ("mbconv",), ("convnext",), ("regnet",))
    assert Genome.decode(genome.encode(choices), choices) == genome
    with pytest.raises(ValueError, match="exactly 5 gene lists"):
        Genome.decode([0] * 5, choices[:4])
    with pytest.raises(ValueError, match="stage2"):
        Genome.decode([0] * 5, (("light",), ("residual",), ("unknown",),
                                 ("convnext",), ("regnet",)))
    with pytest.raises(ValueError, match="exactly 5 gene lists"):
        genome.encode(choices[:4])


def test_validate_model_restores_device_and_individual_module_modes(monkeypatch):
    model = HybridClassifier(Genome.decode([0] * 5), 2)
    model.train()
    model.stages[0].eval()
    states = [module.training for module in model.modules()]
    assert validate_model(model, "cpu") == (1, 256, 7, 7)
    assert next(model.parameters()).device.type == "cpu"
    assert [module.training for module in model.modules()] == states

    def fail(_inputs):
        raise RuntimeError("forward failed")

    monkeypatch.setattr(model, "forward_features", fail)
    with pytest.raises(RuntimeError, match="forward failed"):
        validate_model(model, "cpu")
    assert next(model.parameters()).device.type == "cpu"
    assert [module.training for module in model.modules()] == states


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_validate_model_restores_original_cpu_device_after_cuda_probe():
    model = HybridClassifier(Genome.decode([0] * 5), 2).train()
    model.stages[0].eval()
    states = [module.training for module in model.modules()]
    assert validate_model(model, "cuda") == (1, 256, 7, 7)
    assert next(model.parameters()).device.type == "cpu"
    assert [module.training for module in model.modules()] == states


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_representative_expanded_model_cuda_forward_backward():
    import os

    prior_determinism = torch.are_deterministic_algorithms_enabled()
    prior_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    try:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        model = HybridClassifier(
            Genome("unireplknet", "resnest", "fused_mbconv", "convnextv2",
                   "mobilenetv4_mqa"), 10
        ).cuda().train()
        inputs = torch.randn(1, 3, 224, 224, device="cuda")
        targets = torch.tensor([3], device="cuda")
        loss = torch.nn.functional.cross_entropy(model(inputs), targets)
        loss.backward()
        torch.cuda.synchronize()
        assert torch.isfinite(loss)
        assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
                   for parameter in model.parameters())
    finally:
        torch.use_deterministic_algorithms(prior_determinism)
        if prior_workspace is None:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
        else:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = prior_workspace
