import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from nas.losses import make_loss, resolve_loss


def test_balanced_weights_use_train_labels_only():
    dataset = TensorDataset(torch.zeros(4, 1), torch.tensor([0, 0, 0, 1]))
    loader = DataLoader(dataset)
    spec = resolve_loss({"loss": {"name": "focal", "class_weights": "balanced", "gamma": 2}},
                        {}, loader, 2)
    assert spec["class_weights"] == pytest.approx([2 / 3, 2])
    assert spec["gamma"] == 2
    with pytest.raises(ValueError, match="every class"):
        resolve_loss({"loss": {"class_weights": "balanced"}}, {}, loader, 3)


def test_focal_weighted_reduction_and_validation():
    spec = {"name": "focal", "class_weights": [1., 3.], "gamma": 2.}
    loss = make_loss(spec, "cpu")
    logits = torch.tensor([[2., 0.], [0., 1.]])
    labels = torch.tensor([0, 1])
    p = torch.softmax(logits, 1)[torch.arange(2), labels]
    expected = (-torch.log(p) * (1 - p) ** 2 * torch.tensor([1., 3.])).sum() / 4
    assert loss(logits, labels).item() == pytest.approx(expected.item())
    zero_gamma = make_loss({**spec, "gamma": 0.}, "cpu")
    cross_entropy = make_loss({"name": "cross_entropy", "class_weights": [1., 3.]}, "cpu")
    assert zero_gamma(logits, labels).item() == pytest.approx(cross_entropy(logits, labels).item())
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_loss({"loss": {"name": "other"}}, {}, None, 2)


def test_effective_number_weights_use_only_training_counts():
    dataset = TensorDataset(torch.zeros(4, 1), torch.tensor([0, 0, 0, 1]))
    loader = DataLoader(dataset)
    spec = resolve_loss({"loss": {"class_weights": {"strategy": "effective_number", "beta": .5}}},
                        {}, loader, 2)
    assert spec["class_weights"] == pytest.approx([8 / 11, 14 / 11])
    assert sum(spec["class_weights"]) == pytest.approx(2)
    with pytest.raises(ValueError, match="every class"):
        resolve_loss({"loss": {"class_weights": {"strategy": "effective_number", "beta": .5}}},
                     {}, loader, 3)
    with pytest.raises(ValueError, match="beta"):
        resolve_loss({"loss": {"class_weights": {"strategy": "effective_number", "beta": 1}}},
                     {}, loader, 2)


def test_pilot_enos_weights_are_training_only_and_equal_for_balanced_cifar10():
    from nas.config import load_config

    pilot = load_config("configs/cifar10_nas_pilot.yaml")
    labels = torch.arange(10).repeat_interleave(4500)
    train_only_loader = DataLoader(
        TensorDataset(torch.zeros(len(labels), 1), labels), batch_size=16)
    resolved = resolve_loss(pilot["dataset"], pilot["training"], train_only_loader, 10)
    assert resolved["class_weights"] == pytest.approx([1.0] * 10, abs=1e-12)
    assert sum(resolved["class_weights"]) / 10 == pytest.approx(1.0)
    assert resolved["reduction"] == "mean"
    loss = make_loss(resolved, "cpu")
    assert isinstance(loss, torch.nn.CrossEntropyLoss)
    assert loss.weight.tolist() == pytest.approx([1.0] * 10, abs=1e-6)


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("smoothing", [0., .2])
def test_epoch_weighted_cross_entropy_matches_pytorch(reduction, smoothing):
    from nas.training import run_epoch

    logits = torch.tensor([[2., 0.], [0., 1.], [.2, .8], [1., 1.]])
    labels = torch.tensor([0, 1, 1, 0])
    weights = [1., 3.]
    loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
    spec = {"name": "cross_entropy", "class_weights": weights, "reduction": reduction,
            "label_smoothing": smoothing}
    actual = run_epoch(torch.nn.Identity(), loader, "cpu", 2, make_loss(spec, "cpu"))["loss"]
    expected = torch.nn.functional.cross_entropy(logits, labels, weight=torch.tensor(weights),
                                                  reduction=reduction, label_smoothing=smoothing)
    assert actual == pytest.approx(expected.item())


def test_focal_sum_is_weighted_sum():
    logits = torch.tensor([[2., 0.], [0., 1.]])
    labels = torch.tensor([0, 1])
    spec = {"name": "focal", "class_weights": [1., 3.], "gamma": 2., "reduction": "sum"}
    p = torch.softmax(logits, 1)[torch.arange(2), labels]
    expected = (-torch.log(p) * (1 - p) ** 2 * torch.tensor([1., 3.])).sum()
    assert make_loss(spec, "cpu")(logits, labels).item() == pytest.approx(expected.item())
