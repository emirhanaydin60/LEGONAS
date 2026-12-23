"""Metrics and explicitly scoped compute measurements."""

import copy
import statistics
import time

import torch
from torch import nn

from .flops import OperationCounter, CONVENTION, FLOP_MODEL_VERSION
from .models import reparameterize_model


def classification_metrics(confusion):
    confusion = confusion.to(torch.float64)
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1] or confusion.sum() == 0:
        raise ValueError("A nonempty square confusion matrix is required")
    tp = confusion.diag()
    actual, predicted = confusion.sum(1), confusion.sum(0)
    precision = torch.where(predicted > 0, tp / predicted.clamp_min(1), 0)
    recall = torch.where(actual > 0, tp / actual.clamp_min(1), 0)
    f1 = torch.where(precision + recall > 0,
                     2 * precision * recall / (precision + recall).clamp_min(1e-12), 0)
    return {"accuracy": (tp.sum() / confusion.sum()).item(),
            "balanced_accuracy": recall[actual > 0].mean().item(),
            "precision_macro": precision.mean().item(),
            "recall_macro": recall.mean().item(),
            "macro_f1": f1.mean().item()}


def model_cost(model, input_shape=(1, 3, 224, 224)):
    """Measure theoretical FLOPs and separately report non-arithmetic scalar operations."""
    device = next(model.parameters()).device
    counter = OperationCounter()
    handles = []
    modules = dict(model.named_modules())
    names = ("stem", "stages.0", "stages.1", "stages.2", "stages.3", "pool", "head")
    for name in names:
        if name in modules:
            def enter(module, inputs, component=name):
                counter.component = component
            def leave(module, inputs, output):
                counter.component = "other"
            handles.append(modules[name].register_forward_pre_hook(enter))
            handles.append(modules[name].register_forward_hook(leave))
    was_training = model.training
    try:
        model.eval()
        x = torch.zeros(input_shape, device=device)
        with torch.inference_mode(), counter:
            model(x)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    components = {}
    component_parameters = set()
    for name in names:
        component = modules.get(name)
        if component is not None:
            component_parameters.update(id(p) for p in component.parameters() if p.requires_grad)
            components[name] = {
                "parameters": sum(p.numel() for p in component.parameters() if p.requires_grad),
                "flops": counter.flops[name],
                "scalar_ops": counter.scalar_ops[name],
            }
    other_parameters = sum(p.numel() for p in model.parameters()
                           if p.requires_grad and id(p) not in component_parameters)
    if other_parameters or counter.flops["other"] or counter.scalar_ops["other"]:
        components["other"] = {"parameters": other_parameters, "flops": counter.flops["other"],
                               "scalar_ops": counter.scalar_ops["other"]}
    training_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    deployed = copy.deepcopy(model).cpu().eval()
    reparameterize_model(deployed)
    inference_parameters = sum(p.numel() for p in deployed.parameters() if p.requires_grad)
    return {"parameters": training_parameters,
            "training_parameters": training_parameters,
            "inference_parameters": inference_parameters,
            "flops": sum(counter.flops.values()),
            "non_flop_scalar_ops": sum(counter.scalar_ops.values()),
            "flops_convention": CONVENTION, "flops_method": "PyTorch TorchDispatchMode",
            "flops_model_version": FLOP_MODEL_VERSION, "operators": dict(counter.by_operator),
            "input_shape": list(input_shape), "components": components}


def latency(model, input_shape=(1, 3, 224, 224), warmup=3, repeats=10):
    if warmup < 0 or repeats < 1:
        raise ValueError("Invalid latency measurement counts")
    device = next(model.parameters()).device
    x = torch.zeros(input_shape, device=device)
    was_training = model.training
    try:
        model.eval()
        with torch.inference_mode():
            for _ in range(warmup):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            samples = []
            for _ in range(repeats):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                model(x)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                samples.append(1000 * (time.perf_counter() - start))
    finally:
        model.train(was_training)
    return {"milliseconds_per_batch": statistics.fmean(samples),
            "standard_deviation_milliseconds_per_batch": statistics.pstdev(samples),
            "device": str(device), "input_shape": list(input_shape),
            "warmup": warmup, "repeats": repeats}
