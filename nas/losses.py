"""Dataset-configured classification losses and train-only class weights."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset, TensorDataset


def training_targets(dataset):
    if isinstance(dataset, TensorDataset):
        return dataset.tensors[1].tolist()
    if isinstance(dataset, Subset):
        targets = training_targets(dataset.dataset)
        return [targets[i] for i in dataset.indices]
    if hasattr(dataset, "targets"):
        return list(dataset.targets)
    if hasattr(dataset, "samples"):
        return [label for _, label in dataset.samples]
    raise TypeError(f"Dataset does not expose training labels: {type(dataset).__name__}")


def resolve_loss(dataset_config, training_config, train_loader, classes):
    spec = dataset_config.get("loss", {})
    if not isinstance(spec, dict):
        raise ValueError("dataset.loss must be a mapping")
    unknown = set(spec) - {"name", "class_weights", "gamma", "reduction", "label_smoothing"}
    if unknown:
        raise ValueError(f"Unknown loss settings: {sorted(unknown)}")
    if "class_weights" in spec and "class_weights" in training_config:
        raise ValueError("Configure class_weights in dataset.loss or training, not both")
    weights = spec.get("class_weights", training_config.get("class_weights"))
    if isinstance(weights, (str, dict)):
        if isinstance(weights, str) and weights != "balanced":
            raise ValueError("class_weights string must be 'balanced'")
        if isinstance(weights, dict):
            if set(weights) - {"strategy", "beta", "normalization"} or weights.get("strategy") != "effective_number":
                raise ValueError("class_weights mapping requires effective_number strategy")
            beta = weights.get("beta")
            if (isinstance(beta, bool) or not isinstance(beta, (int, float))
                    or not math.isfinite(beta) or not 0 <= beta < 1):
                raise ValueError("effective_number beta must be in [0, 1)")
            if weights.get("normalization", "mean_one") != "mean_one":
                raise ValueError("effective_number normalization must be mean_one")
        counts = torch.bincount(torch.tensor(training_targets(train_loader.dataset), dtype=torch.int64),
                                minlength=classes)
        if len(counts) != classes or bool((counts == 0).any()):
            raise ValueError("Computed weights require every class in the training split")
        counts = counts.to(torch.float64)
        if isinstance(weights, str):
            weights = (counts.sum() / (classes * counts)).tolist()
        else:
            effective = (torch.ones_like(counts) if beta == 0 else
                         (1 - beta) / (-torch.expm1(counts * math.log(beta))))
            weights = (effective * classes / effective.sum()).tolist()
    if weights is not None:
        if not isinstance(weights, (list, tuple)) or len(weights) != classes:
            raise ValueError("class_weights must contain one positive value per class")
        weights = [float(weight) for weight in weights]
        if any(not math.isfinite(weight) or weight <= 0 for weight in weights):
            raise ValueError("class_weights must be finite and positive")
    name = spec.get("name", "cross_entropy")
    if name not in ("cross_entropy", "focal"):
        raise ValueError(f"Unsupported loss: {name}")
    reduction = spec.get("reduction", "mean")
    if reduction not in ("mean", "sum"):
        raise ValueError("Loss reduction must be mean or sum")
    result = {"name": name, "class_weights": weights, "reduction": reduction}
    if name == "focal":
        gamma = float(spec.get("gamma", 2.0))
        if not math.isfinite(gamma) or gamma < 0:
            raise ValueError("Focal gamma must be finite and nonnegative")
        result["gamma"] = gamma
    elif "gamma" in spec:
        raise ValueError("gamma is only valid for focal loss")
    if name == "cross_entropy":
        smoothing = float(spec.get("label_smoothing", 0))
        if not math.isfinite(smoothing) or not 0 <= smoothing <= 1:
            raise ValueError("label_smoothing must be between zero and one")
        result["label_smoothing"] = smoothing
    elif "label_smoothing" in spec:
        raise ValueError("label_smoothing is only valid for cross_entropy")
    return result


class FocalLoss(nn.Module):
    def __init__(self, weights, gamma, reduction="mean"):
        super().__init__()
        self.register_buffer("weight", weights)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        log_prob = F.log_softmax(logits, dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)
        losses = -((1 - log_prob.exp()) ** self.gamma) * log_prob
        weights = None if self.weight is None else self.weight[targets]
        if weights is not None:
            losses = losses * weights
        if self.reduction == "sum":
            return losses.sum()
        return losses.mean() if weights is None else losses.sum() / weights.sum()


def make_loss(spec, device):
    if spec.get("reduction", "mean") not in ("mean", "sum"):
        raise ValueError("Loss reduction must be mean or sum")
    weights = spec["class_weights"]
    tensor = None if weights is None else torch.tensor(weights, dtype=torch.float32, device=device)
    if spec["name"] == "cross_entropy":
        return nn.CrossEntropyLoss(weight=tensor, reduction=spec.get("reduction", "mean"),
                                   label_smoothing=spec.get("label_smoothing", 0))
    if spec["name"] == "focal":
        return FocalLoss(tensor, spec["gamma"], spec.get("reduction", "mean"))
    raise ValueError(f"Unsupported loss: {spec['name']}")
