"""Train a fixed finalist with an explicit, provenance-tracked protocol."""

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torchvision
import yaml
from torch.nn import functional as F
from torchvision import models as torchvision_models
from torchvision import transforms

from nas import data, evaluation, losses, models, training
from nas.config import resolve_config
from nas.preprocessing import resize
from nas.provenance import search_data_fingerprint, test_data_fingerprint
from nas.search_space import Genome, validate_genome


GENES = ("stem", "stage1", "stage2", "stage3", "stage4")
TORCHVISION_MODELS = (
    "resnet18", "mobilenet_v2", "mobilenet_v3_small", "efficientnet_b0",
    "shufflenet_v2_x1_0", "regnet_y_400mf",
    "shufflenet_v2_x0_5",   # 0.35M with 10 classes; smallest published baselines
)
# Recent lightweight baselines from timm (random init, never pretrained). Parameter
# counts with 10 classes: lcnet_050 0.61M, starnet_s050 0.42M,
# mobilenetv3_small_050 0.58M, mobilevit_xxs 0.95M, repghostnet_050 1.05M,
# edgenext_xx_small 1.16M, convnextv2_atto 3.39M.
TIMM_MODELS = (
    "lcnet_050", "starnet_s050", "mobilenetv3_small_050",
    "mobilevit_xxs", "repghostnet_050", "edgenext_xx_small", "convnextv2_atto",
    "lcnet_035", "mobilenetv2_035",   # 0.38M / 0.41M with 10 classes
)


class GlobalSpatialMean(torch.nn.Module):
    """Deterministic replacement for AdaptiveAvgPool2d(1).

    CUDA's adaptive_avg_pool2d backward is non-deterministic and raises under
    torch.use_deterministic_algorithms(True), which the search protocol enables.
    A spatial mean is mathematically identical for output size 1.
    """

    def forward(self, inputs):
        return inputs.mean(dim=(2, 3), keepdim=True)


def make_deterministic(module):
    """Replace every global AdaptiveAvgPool2d in-place; return the number replaced."""
    replaced = 0
    for name, child in list(module.named_children()):
        if (isinstance(child, torch.nn.AdaptiveAvgPool2d)
                and child.output_size in (1, (1, 1))):
            setattr(module, name, GlobalSpatialMean())
            replaced += 1
        elif isinstance(child, torch.nn.AdaptiveAvgPool2d):
            raise ValueError(f"Non-global adaptive pooling is not supported: {name}")
        else:
            replaced += make_deterministic(child)
    return replaced


class TorchvisionClassifier(torch.nn.Module):
    def __init__(self, backbone, num_classes):
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.replaced_pools = make_deterministic(backbone)
        # MobileNetV2 calls functional adaptive_avg_pool2d inside forward().
        self._mobilenet_v2 = isinstance(backbone, torchvision_models.MobileNetV2)

    @property
    def head(self):
        heads = [module for module in self.backbone.modules()
                 if isinstance(module, torch.nn.Linear) and module.out_features == self.num_classes]
        if not heads:
            raise ValueError("Torchvision model has no linear classifier for num_classes")
        return heads[-1]

    def forward(self, inputs):
        if self._mobilenet_v2:
            features = self.backbone.features(inputs).mean(dim=(2, 3))
            return self.backbone.classifier(features)
        return self.backbone(inputs)


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def _read_yaml(path):
    with Path(path).open(encoding="utf-8") as file:
        value = yaml.safe_load(file)
    if not isinstance(value, dict):
        raise ValueError(f"YAML file must contain a mapping: {path}")
    return value


def _deep_merge(base, overlay):
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _merge_protocol_overlay(base, overlay):
    merge_base = copy.deepcopy(base)
    base_training = base.get("training", {})
    overlay_training = overlay.get("training", {})
    for section, default_name in (("optimizer", "adamw"), ("scheduler", "none")):
        base_block = base_training.get(section, {}) if isinstance(base_training, dict) else {}
        overlay_block = overlay_training.get(section) if isinstance(overlay_training, dict) else None
        if (isinstance(overlay_block, dict) and "name" in overlay_block
                and overlay_block["name"] != (
                    base_block.get("name", default_name) if isinstance(base_block, dict)
                    else default_name)):
            merge_base.setdefault("training", {})[section] = copy.deepcopy(overlay_block)
    return _deep_merge(merge_base, overlay)


# Crop size and padding per augmentation name: native image size with 1/8 padding.
CROP = {"random_crop_flip": (32, 4), "random_crop_flip_64": (64, 8),
        "strong_cifar": (32, 4)}


def _normalization(dataset_cfg):
    mean = dataset_cfg.get("mean")
    std = dataset_cfg.get("std")
    if mean is None or std is None:
        if dataset_cfg.get("name") == "cifar10":
            mean, std = [0.4914, 0.4822, 0.4465], [0.2470, 0.2435, 0.2616]
        elif dataset_cfg.get("name") == "cifar100":
            mean, std = [0.5071, 0.4867, 0.4408], [0.2675, 0.2565, 0.2761]
        else:
            mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    return mean, std


def _imagefolder_interpolation(dataset_cfg):
    interpolation = dataset_cfg.get("interpolation")
    modes = {
        "bilinear": transforms.InterpolationMode.BILINEAR,
        "bicubic": transforms.InterpolationMode.BICUBIC,
    }
    return modes.get(interpolation, transforms.InterpolationMode.BILINEAR)


def _build_sbn_tiny_transform(dataset_cfg, evaluation=False):
    mean, std = _normalization(dataset_cfg)
    steps = [
        transforms.Resize((256, 256), interpolation=_imagefolder_interpolation(dataset_cfg),
                          antialias=True),
        transforms.CenterCrop(224) if evaluation else transforms.RandomCrop(224),
    ]
    if not evaluation:
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
    steps.extend((transforms.ToTensor(), transforms.Normalize(mean, std)))
    return transforms.Compose(steps)


def build_train_transform(dataset_cfg, augment, augmentation="random_crop_flip", native=False):
    """Build the train transform; crop/flip, when selected, precede resizing."""
    if augmentation == "sbn_tiny_224":
        if dataset_cfg.get("name") != "imagefolder":
            raise ValueError("sbn_tiny_224 augmentation requires the imagefolder dataset")
        if not augment:
            raise ValueError("sbn_tiny_224 is a training augmentation")
        return _build_sbn_tiny_transform(dataset_cfg)
    steps = []
    if augment:
        size, padding = (32, 4) if native else CROP[augmentation]
        steps.extend((transforms.RandomCrop(size, padding=padding),
                      transforms.RandomHorizontalFlip(p=0.5)))
        if augmentation == "strong_cifar":
            steps.append(transforms.TrivialAugmentWide())
    mean, std = _normalization(dataset_cfg)
    if not native:
        steps.append(resize(dataset_cfg))
    steps.extend((transforms.ToTensor(), transforms.Normalize(mean, std)))
    if augment and augmentation == "strong_cifar":
        steps.append(transforms.RandomErasing(p=0.25))
    return transforms.Compose(steps)


def apply_train_augmentation(train_loader, dataset_cfg, augmentation="random_crop_flip", native=False):
    """Replace only the train base dataset transform, leaving validation untouched."""
    if augmentation != "none" and dataset_cfg.get("horizontal_flip", False):
        warnings.warn(
            "horizontal_flip is replaced by the protocol's RandomHorizontalFlip; no double flip is applied.",
            RuntimeWarning, stacklevel=2)
    # CIFAR train sets are Subsets of their own base dataset; ImageFolder train sets are not wrapped.
    base_dataset = getattr(train_loader.dataset, "dataset", train_loader.dataset)
    if not hasattr(base_dataset, "transform"):
        raise TypeError("Train loader dataset must wrap a transform-capable base dataset")
    if augmentation == "none" and native:
        base_dataset.transform = transforms.Compose([
            step for step in base_dataset.transform.transforms
            if not isinstance(step, transforms.Resize)
        ])
    else:
        base_dataset.transform = build_train_transform(
            dataset_cfg, augment=True, augmentation=augmentation, native=native)


def _apply_eval_transform(loader, dataset_cfg, eval_transform, native=False):
    if native:
        base_dataset = getattr(loader.dataset, "dataset", loader.dataset)
        base_dataset.transform = build_train_transform(dataset_cfg, augment=False, native=True)
        return
    if eval_transform is None:
        return
    if eval_transform != "resize256_centercrop224":
        raise ValueError(f"Unsupported evaluation transform protocol: {eval_transform}")
    if not hasattr(loader.dataset, "transform"):
        raise TypeError("Evaluation loader dataset must expose a transform for eval_transform")
    loader.dataset.transform = _build_sbn_tiny_transform(dataset_cfg, evaluation=True)


def _validate_lr_schedule(schedule, epochs):
    if schedule is None:
        return None
    if not isinstance(schedule, dict):
        raise ValueError("protocol.lr_schedule must be a mapping")
    unknown = set(schedule) - {"name", "milestones", "gamma"}
    if unknown:
        raise ValueError(f"Unknown protocol.lr_schedule settings: {sorted(unknown, key=str)}")
    if schedule.get("name") != "multistep":
        raise ValueError("protocol.lr_schedule.name must be multistep")
    milestones = schedule.get("milestones")
    if (not isinstance(milestones, list) or not milestones
            or any(type(milestone) is not int for milestone in milestones)
            or any(current >= following for current, following in zip(milestones, milestones[1:]))
            or any(milestone < 1 or milestone >= epochs for milestone in milestones)):
        raise ValueError(
            "protocol.lr_schedule.milestones must be non-empty, strictly increasing ints "
            "between 1 and training.epochs - 1")
    gamma = schedule.get("gamma", 0.1)
    if (isinstance(gamma, bool) or not isinstance(gamma, (int, float))
            or not np.isfinite(gamma) or not 0 < gamma < 1):
        raise ValueError("protocol.lr_schedule.gamma must be between zero and one")
    return {"milestones": tuple(milestones), "gamma": float(gamma)}


def _scheduled_learning_rate(learning_rate, epoch, milestones, gamma):
    drops = sum(epoch > milestone for milestone in milestones)
    return learning_rate * gamma ** drops


def _make_lr_schedule_run_epoch(original_run_epoch, learning_rate, schedule, epoch_state):
    def run_epoch_with_lr(model, loader, device, classes, loss_fn, optimizer=None,
                          mixed_precision=False, scaler=None, max_grad_norm=None):
        if optimizer is not None:
            epoch = epoch_state["next"]
            lr = _scheduled_learning_rate(
                learning_rate, epoch, schedule["milestones"], schedule["gamma"])
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = lr
        return original_run_epoch(
            model, loader, device, classes, loss_fn, optimizer=optimizer,
            mixed_precision=mixed_precision, scaler=scaler, max_grad_norm=max_grad_norm)

    return run_epoch_with_lr


def _validate_batch_mix(batch_mix_cfg):
    if not isinstance(batch_mix_cfg, dict):
        raise ValueError("training.batch_mix must be a mapping")
    unknown = set(batch_mix_cfg) - {"mixup_alpha", "cutmix_alpha", "switch_prob"}
    if unknown:
        raise ValueError(f"Unknown training.batch_mix settings: {sorted(unknown, key=str)}")
    resolved = {"mixup_alpha": batch_mix_cfg.get("mixup_alpha", 0.2),
                "cutmix_alpha": batch_mix_cfg.get("cutmix_alpha", 1.0),
                "switch_prob": batch_mix_cfg.get("switch_prob", 0.5)}
    for key in ("mixup_alpha", "cutmix_alpha"):
        value = resolved[key]
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"training.batch_mix.{key} must be finite and positive")
        resolved[key] = float(value)
    switch_prob = resolved["switch_prob"]
    if (isinstance(switch_prob, bool) or not isinstance(switch_prob, (int, float))
            or not np.isfinite(switch_prob) or not 0 <= switch_prob <= 1):
        raise ValueError("training.batch_mix.switch_prob must be between zero and one")
    resolved["switch_prob"] = float(switch_prob)
    return resolved


class _BatchMixer:
    def __init__(self, config, seed, num_classes):
        self.config = _validate_batch_mix(config)
        self.seed = int(seed)
        self.num_classes = int(num_classes)
        self.generator = torch.Generator(device="cpu")
        self.set_epoch(0)

    def set_epoch(self, epoch):
        # Per-epoch seeds make a resumed run reproduce mixing without storing generator state.
        self.generator.manual_seed((self.seed + int(epoch)) % (2**63 - 1))

    def _beta(self, alpha):
        concentration = torch.tensor(float(alpha), dtype=torch.float64)
        first = torch._standard_gamma(concentration, generator=self.generator)
        second = torch._standard_gamma(concentration, generator=self.generator)
        return float((first / (first + second)).item())

    def __call__(self, images, labels):
        if images.ndim < 2 or labels.ndim != 1 or images.shape[0] != labels.shape[0]:
            raise ValueError("Batch mixer expects batched images and one hard label per image")
        batch_size = labels.shape[0]
        if batch_size == 0:
            raise ValueError("Cannot mix an empty batch")
        use_cutmix = torch.rand((), generator=self.generator).item() < self.config["switch_prob"]
        alpha = self.config["cutmix_alpha"] if use_cutmix else self.config["mixup_alpha"]
        lam = self._beta(alpha)
        permutation = torch.randperm(batch_size, generator=self.generator).to(images.device)
        labels = labels.to(device=images.device, dtype=torch.long)
        targets = F.one_hot(labels, num_classes=self.num_classes).to(dtype=images.dtype)
        paired_targets = targets.index_select(0, permutation)
        paired_images = images.index_select(0, permutation)
        if use_cutmix and images.ndim >= 3:
            height, width = images.shape[-2:]
            ratio = float(np.sqrt(1.0 - lam))
            cut_width, cut_height = int(width * ratio), int(height * ratio)
            center_x = int(torch.randint(width, (), generator=self.generator).item())
            center_y = int(torch.randint(height, (), generator=self.generator).item())
            x1, x2 = max(center_x - cut_width // 2, 0), min(center_x + cut_width // 2, width)
            y1, y2 = max(center_y - cut_height // 2, 0), min(center_y + cut_height // 2, height)
            mixed_images = images.clone()
            mixed_images[..., y1:y2, x1:x2] = paired_images[..., y1:y2, x1:x2]
            lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(width * height))
        else:
            mixed_images = images * lam + paired_images * (1.0 - lam)
        mixed_targets = targets * lam + paired_targets * (1.0 - lam)
        return mixed_images, mixed_targets


def make_batch_mixer(batch_mix_cfg, seed, num_classes):
    """Create an optional mixer with a private torch RNG; absent config means no mixing."""
    return None if batch_mix_cfg is None else _BatchMixer(batch_mix_cfg, seed, num_classes)


def mix_batch(images, labels, mixer=None):
    """Mix one training batch, or preserve hard-label inputs when disabled."""
    return (images, labels) if mixer is None else mixer(images, labels)


def _soft_target_loss(logits, targets, loss_config, class_weights):
    smoothing = float(loss_config.get("label_smoothing", 0.0))
    # Smooth a soft label by blending it with the uniform distribution.
    targets = targets * (1.0 - smoothing) + smoothing / logits.shape[1]
    per_example = -(targets * F.log_softmax(logits, dim=1))
    if class_weights is not None:
        per_example = per_example * class_weights.unsqueeze(0)
        denominator = (targets * class_weights.unsqueeze(0)).sum()
    else:
        denominator = targets.new_tensor(targets.shape[0])
    per_example = per_example.sum(dim=1)
    if loss_config.get("reduction", "mean") == "sum":
        return per_example.sum(), denominator
    return per_example.sum() / denominator, denominator


def _run_mixed_epoch(model, loader, device, classes, loss_fn, optimizer, mixer,
                     loss_config, mixed_precision=False, scaler=None, max_grad_norm=None):
    device = torch.device(device)
    if mixed_precision and device.type != "cuda":
        raise ValueError("Mixed precision is supported only on CUDA")
    model.train(True)
    confusion = torch.zeros(classes, classes, dtype=torch.int64)
    loss_sum = 0.0
    denominator = 0.0
    with torch.set_grad_enabled(True):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            images, targets = mix_batch(images, labels, mixer)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=mixed_precision):
                logits = model(images)
                loss, batch_weight = _soft_target_loss(logits, targets, loss_config, loss_fn.weight)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss during training")
            if scaler is not None:
                scaler.scale(loss).backward()
                if max_grad_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm,
                                                   error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm,
                                                   error_if_nonfinite=True)
                optimizer.step()
            weight = float(batch_weight.detach())
            loss_sum += loss.item() if loss_fn.reduction == "sum" else loss.item() * weight
            denominator += weight
            truth = targets.argmax(dim=1)
            indices = (truth * classes + logits.argmax(1)).detach().cpu()
            confusion += torch.bincount(indices, minlength=classes * classes).reshape(classes, classes)
    if denominator <= 0:
        raise ValueError("Empty dataset or zero loss weights")
    from nas.evaluation import classification_metrics
    return {"loss": loss_sum if loss_fn.reduction == "sum" else loss_sum / denominator,
            **classification_metrics(confusion),
            "confusion_matrix": confusion.tolist()}


def _save_test_predictions(output, recorded, loader, metrics):
    """Store per-sample test targets, predictions and logits for paired tests (McNemar).

    Added 2026-11-29 after the first runs. Never raises: a problem is
    reported in the returned dict so the already-logged test result is still written.
    The confusion matrix rebuilt from the stored arrays must equal the one in `metrics`.
    """
    try:
        logits = torch.cat(recorded)
        targets = torch.as_tensor(getattr(loader.dataset, "targets"))
        if logits.shape[0] != targets.shape[0]:
            return {"saved": False, "error": f"{logits.shape[0]} outputs for {targets.shape[0]} targets"}
        preds = logits.argmax(dim=1)
        classes = logits.shape[1]
        confusion = torch.zeros(classes, classes, dtype=torch.long)
        confusion.index_put_((targets, preds), torch.ones_like(targets), accumulate=True)
        consistent = confusion.tolist() == metrics.get("confusion_matrix")
        path = output / "test_predictions.npz"
        np.savez_compressed(path, targets=targets.numpy().astype(np.int16), predictions=preds.numpy().astype(np.int16),
                            logits=logits.numpy().astype(np.float16))
        return {"saved": True, "file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "n": int(targets.shape[0]), "matches_confusion_matrix": consistent}
    except Exception as exc:  # noqa: BLE001 - must not lose the logged test result
        return {"saved": False, "error": f"{type(exc).__name__}: {exc}"}


def _split_indices(loader):
    dataset = loader.dataset
    indices = getattr(dataset, "indices", list(range(len(dataset))))
    return [int(index) for index in indices]


def _indices_digest(indices):
    return _sha256_bytes(_canonical(sorted(indices)))


def _load_model(model_spec, config):
    if model_spec.startswith("genome:"):
        parts = model_spec[len("genome:"):].split(",")
        if len(parts) != len(GENES):
            raise ValueError("genome model spec must contain stem and four stage choices")
        genome = Genome(*parts)
        validate_genome(genome)
        model_config = models.resolve_model_config(config.get("model"))
        return models.HybridClassifier(genome, config["dataset"]["num_classes"], model_config)
    if model_spec.startswith("run:"):
        run_dir = Path(model_spec[len("run:"):])
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
        run_dir = run_dir.resolve()
        with (run_dir / "run.json").open(encoding="utf-8") as file:
            run_state = json.load(file)
        genome_values = run_state.get("genome")
        if not isinstance(genome_values, dict):
            raise ValueError(f"run.json has no genome: {run_dir}")
        genome = Genome(*(genome_values[key] for key in GENES))
        architecture_path = run_dir / "architecture.json"
        with architecture_path.open(encoding="utf-8") as file:
            architecture = json.load(file)
        if architecture.get("genome") != genome_values:
            raise ValueError(f"run.json and architecture.json genomes differ: {run_dir}")
        experiment_config = _read_yaml(run_dir.parent / "config.yaml")
        model_config = models.resolve_model_config(experiment_config.get("model"))
        return models.HybridClassifier(genome, config["dataset"]["num_classes"], model_config)
    if model_spec.startswith("torchvision:"):
        name = model_spec[len("torchvision:"):]
        if name not in TORCHVISION_MODELS:
            raise ValueError(f"Unsupported torchvision model: {name}")
        constructor = getattr(torchvision_models, name)
        backbone = constructor(weights=None, num_classes=config["dataset"]["num_classes"])
        return TorchvisionClassifier(backbone, config["dataset"]["num_classes"])
    if model_spec.startswith("timm:"):
        import timm

        name = model_spec[len("timm:"):]
        if name not in TIMM_MODELS:
            raise ValueError(f"Unsupported timm model: {name}")
        backbone = timm.create_model(name, pretrained=False,
                                     num_classes=config["dataset"]["num_classes"])
        return TorchvisionClassifier(backbone, config["dataset"]["num_classes"])
    if model_spec.startswith("cifar_resnet:"):   # He et al. 2016 CIFAR ResNet-20/32/56
        from scripts.cifar_resnet import cifar_resnet   # ROOT is on sys.path (works with python -I)

        return cifar_resnet(model_spec[len("cifar_resnet:"):], config["dataset"]["num_classes"])
    if model_spec.startswith("small:"):   # published networks below 270k parameters
        from scripts.small_nets import small_net

        classes = config["dataset"]["num_classes"]
        return TorchvisionClassifier(small_net(model_spec[len("small:"):], classes), classes)
    raise ValueError("Model spec must be genome:..., run:<run_dir>, torchvision:<name>, timm:<name>, "
                     "cifar_resnet:<8|14|20|32|56> or small:<name>")


def _test_guard(model_spec, seed, protocol_sha256, output, test_log, allow_retest):
    if (output / "test_metrics.json").exists() and not allow_retest:
        raise PermissionError("Test metrics already exist for this output; use --allow-retest to repeat")
    if not test_log.exists():
        return
    with test_log.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed test log at {test_log}:{line_number}") from exc
            if (record.get("model") == model_spec and record.get("seed") == seed
                    and record.get("protocol_sha256") == protocol_sha256 and not allow_retest):
                raise PermissionError("This model/seed/protocol already accessed the test set; "
                                      "use --allow-retest to repeat")


def _append_test_log(path, model_spec, seed, protocol_sha256, output, retest):
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "model": model_spec, "seed": seed, "protocol_sha256": protocol_sha256,
        "output": str(output), "time": datetime.now(timezone.utc).isoformat(),
        "retest": bool(retest),
    }
    with path.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _write_history_csv(path, history):
    fields = ("epoch", "lr", "train_loss", "train_macro_f1", "val_loss", "val_accuracy",
              "val_macro_f1", "checkpoint_epoch", "early_stopping_counter")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in history:
            train_metrics, val_metrics = row["train"], row["validation"]
            writer.writerow({
                "epoch": row["epoch"], "lr": row["learning_rate"],
                "train_loss": train_metrics["loss"], "train_macro_f1": train_metrics["macro_f1"],
                "val_loss": val_metrics["loss"] if val_metrics else "",
                "val_accuracy": val_metrics["accuracy"] if val_metrics else "",
                "val_macro_f1": val_metrics["macro_f1"] if val_metrics else "",
                "checkpoint_epoch": row["checkpoint_epoch"],
                "early_stopping_counter": row["early_stopping_counter"],
            })


def _measure_cost(model, model_spec, device, skip_latency, native=False):
    size = 32 if native else 224
    input_shape = (1, 3, size, size)
    cpu_model = copy.deepcopy(model).cpu().eval()
    training_parameters = sum(parameter.numel() for parameter in cpu_model.parameters()
                              if parameter.requires_grad)
    genome_model = model_spec.startswith(("genome:", "run:"))
    nas_cost = evaluation.model_cost(cpu_model, input_shape=input_shape) if genome_model else None
    inference_parameters = (nas_cost["inference_parameters"] if nas_cost is not None
                           else training_parameters)
    from torch.utils.flop_counter import FlopCounterMode

    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        cpu_model(torch.zeros(input_shape))
    flopcounter_flops = counter.get_total_flops()
    result = {
        "model_spec": model_spec,
        "input_shape": list(input_shape),
        "device": str(device),
        "skip_latency": bool(skip_latency),
        "training_parameters": training_parameters,
        "inference_parameters": inference_parameters,
        "flops_flopcounter": flopcounter_flops,
        "macs_flopcounter": flopcounter_flops / 2,
    }
    if nas_cost is not None:
        result.update({
            "flops_nas": nas_cost["flops"],
            "macs_nas": nas_cost["flops"] / 2,
            "flops_nas_note": "macs_nas is computed as flops_nas / 2 for convention comparison.",
            "nas_cost": nas_cost,
        })
    latency = {
        "gpu_bs1": None, "gpu_bs32": None,
        "cpu_threads1_bs1": None, "cpu_threads4_bs1": None,
    }
    reasons = {}
    if skip_latency:
        reasons = {key: "Skipped by --skip-latency" for key in latency}
    else:
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
            latency["gpu_bs1"] = evaluation.latency(model, input_shape, warmup=10, repeats=30)
            torch.cuda.synchronize(device)
            latency["gpu_bs32"] = evaluation.latency(model, (32, *input_shape[1:]), warmup=10, repeats=30)
        else:
            reasons["gpu_bs1"] = "Not measured because the selected device is CPU"
            reasons["gpu_bs32"] = "Not measured because the selected device is CPU"
        # CPU latency is always measured on a CPU copy: it supports the deployment-efficiency claim.
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            latency["cpu_threads1_bs1"] = evaluation.latency(
                cpu_model, input_shape, warmup=5, repeats=20)
            torch.set_num_threads(4)
            latency["cpu_threads4_bs1"] = evaluation.latency(
                cpu_model, input_shape, warmup=5, repeats=20)
        finally:
            torch.set_num_threads(previous_threads)
    if reasons:
        result["latency_not_measured_reason"] = reasons
    result["latency"] = latency
    return result


def run(args):
    base_path = args.base_config if args.base_config.is_absolute() else ROOT / args.base_config
    protocol_path = args.protocol_config if args.protocol_config.is_absolute() else ROOT / args.protocol_config
    base_bytes, protocol_bytes = base_path.read_bytes(), protocol_path.read_bytes()
    base = _read_yaml(base_path)
    overlay = _read_yaml(protocol_path)
    unknown = set(overlay) - {"protocol", "training", "dataset"}
    if unknown:
        raise ValueError(f"Protocol overlay has unsupported top-level keys: {sorted(unknown)}")
    protocol = overlay.pop("protocol", {})
    if not isinstance(protocol, dict):
        raise ValueError("Protocol metadata must be a mapping")
    if set(protocol) - {
        "name", "evaluate_test", "augmentation", "eval_transform", "lr_schedule", "native_resolution"
    }:
        raise ValueError(
            "Protocol metadata supports only name, evaluate_test, augmentation, eval_transform, "
            "lr_schedule, and native_resolution")
    native = protocol.get("native_resolution", False)
    if not isinstance(native, bool):
        raise ValueError("protocol.native_resolution must be a bool")
    augmentation = protocol.get("augmentation", "none")
    if augmentation not in ("none", *CROP, "sbn_tiny_224"):
        raise ValueError(f"Unsupported augmentation protocol: {augmentation}")
    eval_transform = protocol.get("eval_transform")
    if ("eval_transform" in protocol
            and eval_transform != "resize256_centercrop224"):
        raise ValueError(f"Unsupported evaluation transform protocol: {eval_transform}")
    merged = _merge_protocol_overlay(base, overlay)
    if native:
        if merged.get("dataset", {}).get("name") != "cifar10":
            raise ValueError("protocol.native_resolution requires the cifar10 dataset")
        if eval_transform is not None or augmentation == "sbn_tiny_224":
            raise ValueError("protocol.native_resolution cannot be combined with eval_transform or sbn_tiny_224")
    if "lr_schedule" in protocol and protocol["lr_schedule"] is None:
        raise ValueError("protocol.lr_schedule must be a mapping")
    lr_schedule = _validate_lr_schedule(
        protocol["lr_schedule"] if "lr_schedule" in protocol else None,
        merged.get("training", {}).get("epochs"))
    if lr_schedule is not None:
        scheduler = merged.get("training", {}).get("scheduler", {})
        if not isinstance(scheduler, dict) or scheduler.get("name", "none") != "none":
            raise ValueError("lr_schedule requires training.scheduler none")
        if "batch_mix" in merged.get("training", {}):
            raise ValueError("protocol.lr_schedule cannot be combined with training.batch_mix")
        if merged.get("training", {}).get("learning_rate") is None:
            raise ValueError("protocol.lr_schedule requires training.learning_rate")
    if augmentation == "sbn_tiny_224" and merged.get("dataset", {}).get("name") != "imagefolder":
        raise ValueError("sbn_tiny_224 augmentation requires the imagefolder dataset")
    merged["seed"] = args.seed
    merged.setdefault("training", {})["seed"] = args.seed
    batch_mix_cfg = None
    config_for_validation = merged
    if "batch_mix" in merged["training"]:
        batch_mix_cfg = _validate_batch_mix(merged["training"]["batch_mix"])
        merged["training"]["batch_mix"] = batch_mix_cfg
        config_for_validation = copy.deepcopy(merged)
        config_for_validation["training"].pop("batch_mix")
    dataset = merged.get("dataset", {})
    if dataset.get("root") and not Path(dataset["root"]).is_absolute():
        dataset["root"] = str((ROOT / dataset["root"]).resolve())
    if config_for_validation is not merged:
        config_for_validation["dataset"] = copy.deepcopy(merged["dataset"])
    config = resolve_config(config_for_validation)
    if batch_mix_cfg is not None:
        config["training"]["batch_mix"] = batch_mix_cfg
    training_for_hash = copy.deepcopy(config["training"])
    training_for_hash.pop("seed", None)
    protocol_sha256 = _sha256_bytes(_canonical({
        "training": training_for_hash, "dataset": config["dataset"], "protocol": protocol,
    }))
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output = output.resolve()
    test_log = args.test_log if args.test_log.is_absolute() else ROOT / args.test_log
    test_log = test_log.resolve()
    output.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    status_path = output / "status.json"
    status = {"state": "running", "started_at": started_at, "updated_at": started_at,
              "epoch": 0, "error": None}
    _atomic_json(status_path, status)
    try:
        evaluate_test = bool(args.evaluate_test or protocol.get("evaluate_test", False))
        if evaluate_test:
            try:
                _test_guard(args.model, args.seed, protocol_sha256, output, test_log, args.allow_retest)
            except PermissionError as exc:
                raise SystemExit(2) from exc

        train_loader, val_loader = data.loaders(config["dataset"], args.seed)
        train_indices_before, val_indices_before = _split_indices(train_loader), _split_indices(val_loader)
        data_fingerprint = search_data_fingerprint(config["dataset"], train_loader, val_loader)
        if native or augmentation in CROP or augmentation == "sbn_tiny_224":
            if augmentation == "strong_cifar" and config["dataset"]["name"] != "cifar10":
                raise ValueError("strong_cifar augmentation requires the CIFAR-10 dataset")
            if config["dataset"]["name"] not in ("cifar10", "cifar100", "imagefolder"):
                raise ValueError("random_crop_flip requires a transform-backed image dataset")
            apply_train_augmentation(train_loader, config["dataset"], augmentation, native)
            if (train_indices_before != _split_indices(train_loader)
                    or val_indices_before != _split_indices(val_loader)):
                raise AssertionError("Augmentation changed train/validation split indices")
            if search_data_fingerprint(config["dataset"], train_loader, val_loader) != data_fingerprint:
                raise AssertionError("Augmentation unexpectedly changed the data split fingerprint")
        _apply_eval_transform(val_loader, config["dataset"], eval_transform, native)
        split_digests = {
            "train": _indices_digest(train_indices_before),
            "val": _indices_digest(val_indices_before),
        }
        loss_config = losses.resolve_loss(
            config["dataset"], config["training"], train_loader, config["dataset"]["num_classes"])
        if batch_mix_cfg is not None and loss_config["name"] != "cross_entropy":
            raise ValueError("training.batch_mix requires cross_entropy loss")
        config["loss"] = loss_config
        config_sha256 = _sha256_bytes(_canonical(config))

        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        training.seed_everything(args.seed, config.get("deterministic", True))
        model = _load_model(args.model, config)
        training.seed_everything(args.seed, config.get("deterministic", True))
        model = model.to(device)

        environment = {
            "python": sys.version.split()[0], "torch": torch.__version__,
            "torchvision": torchvision.__version__, "cuda_available": torch.cuda.is_available(),
            "device": str(device),
        }
        resolved = {
            "config": config, "sha256": config_sha256, "seed": args.seed,
            "model_spec": args.model, "protocol_sha256": protocol_sha256,
            "base_config_sha256": _sha256_bytes(base_bytes),
            "protocol_config_sha256": _sha256_bytes(protocol_bytes),
            "data_fingerprint": data_fingerprint, "split_indices_sha256": split_digests,
            "loss": loss_config, "environment": environment,
        }
        if (batch_mix_cfg is not None or augmentation in ("strong_cifar", "sbn_tiny_224")
                or eval_transform is not None or lr_schedule is not None
                or "native_resolution" in protocol):
            resolved["protocol"] = protocol
        _atomic_json(output / "resolved_config.json", resolved)

        recovery_path = output / "recovery.pt"
        recovery_identity = _sha256_bytes(
            _canonical(config) + args.model.encode("utf-8") + str(args.seed).encode("ascii")
            + data_fingerprint.encode("ascii"))
        epoch_state = {"next": 1}
        # Recovery stores the next zero-based training index; the LR schedule uses 1-based epochs.
        if recovery_path.exists():
            recovery = training.load_training_recovery(recovery_path)
            status["epoch"] = int(recovery["next_epoch"])
            epoch_state["next"] = int(recovery["next_epoch"]) + 1
        def epoch_checkpoint():
            recovery = training.load_training_recovery(recovery_path)
            if lr_schedule is not None:
                epoch_state["next"] = int(recovery["next_epoch"]) + 1
            status.update(epoch=int(recovery["next_epoch"]), updated_at=datetime.now(timezone.utc).isoformat())
            _atomic_json(status_path, status)

        train_options = {
            "loss_config": loss_config, "recovery_path": recovery_path,
            "recovery_identity": recovery_identity, "on_epoch_checkpoint": epoch_checkpoint,
            "checkpoint_metadata": {"model_spec": args.model, "seed": args.seed,
                                    "data_fingerprint": data_fingerprint},
        }
        if batch_mix_cfg is None and lr_schedule is None:
            history, best = training.train(
                model, train_loader, val_loader, config["training"], device,
                output / "best_checkpoint.pt", **train_options)
        elif batch_mix_cfg is not None:
            first_epoch = (int(training.load_training_recovery(recovery_path)["next_epoch"])
                           if recovery_path.exists() else 0)
            mixer = make_batch_mixer(batch_mix_cfg, args.seed, config["dataset"]["num_classes"])
            original_run_epoch = training.run_epoch
            epoch_index = [first_epoch]

            def run_mixed_epoch(model, loader, device, classes, loss_fn, optimizer=None,
                                mixed_precision=False, scaler=None, max_grad_norm=None):
                if optimizer is None:
                    return original_run_epoch(
                        model, loader, device, classes, loss_fn,
                        mixed_precision=mixed_precision, scaler=scaler,
                        max_grad_norm=max_grad_norm)
                mixer.set_epoch(epoch_index[0])
                epoch_index[0] += 1
                return _run_mixed_epoch(
                    model, loader, device, classes, loss_fn, optimizer, mixer, loss_config,
                    mixed_precision=mixed_precision, scaler=scaler,
                    max_grad_norm=max_grad_norm)

            training.run_epoch = run_mixed_epoch
            try:
                history, best = training.train(
                    model, train_loader, val_loader, config["training"], device,
                    output / "best_checkpoint.pt", **train_options)
            finally:
                training.run_epoch = original_run_epoch
        else:
            original_run_epoch = training.run_epoch
            training.run_epoch = _make_lr_schedule_run_epoch(
                original_run_epoch, config["training"]["learning_rate"], lr_schedule, epoch_state)
            try:
                history, best = training.train(
                    model, train_loader, val_loader, config["training"], device,
                    output / "best_checkpoint.pt", **train_options)
            finally:
                training.run_epoch = original_run_epoch
        _atomic_json(output / "history.json", history)
        _write_history_csv(output / "history.csv", history)
        best_epoch = max((row["epoch"] for row in history
                          if row["checkpoint_epoch"] == row["epoch"]), default=None)
        _atomic_json(output / "metrics.json", {
            "validation": {key: value for key, value in best.items() if key != "confusion_matrix"},
            "best_epoch": best_epoch, "model_spec": args.model, "seed": args.seed,
            "protocol_sha256": protocol_sha256, "data_fingerprint": data_fingerprint,
        })
        _atomic_json(output / "cost.json", _measure_cost(model, args.model, device, args.skip_latency, native))

        test_macro_f1 = None
        if evaluate_test:
            checkpoint = torch.load(output / "best_checkpoint.pt", map_location=device, weights_only=True)
            model.load_state_dict(checkpoint["model"])
            retest = bool(args.allow_retest)
            _append_test_log(test_log, args.model, args.seed, protocol_sha256, output, retest)
            test_loader = data.test_loader(config["dataset"], args.seed, allow_train_val_overlap=True)
            _apply_eval_transform(test_loader, config["dataset"], eval_transform, native)
            fingerprint = test_data_fingerprint(config["dataset"], test_loader)
            recorded = []   # logits captured during the same single test pass (no second pass)
            hook = model.register_forward_hook(lambda _m, _i, out: recorded.append(out.detach().float().cpu()))
            try:
                test_metrics = training.run_epoch(
                    model, test_loader, device, config["dataset"]["num_classes"],
                    losses.make_loss(loss_config, device))
            finally:
                hook.remove()
            if test_data_fingerprint(config["dataset"], test_loader) != fingerprint:
                raise AssertionError("Test data fingerprint changed during evaluation")
            _atomic_json(output / "test_metrics.json", {
                "model_spec": args.model, "seed": args.seed, "protocol_sha256": protocol_sha256,
                "test": test_metrics, "test_data_fingerprint": fingerprint, "retest": retest,
                "test_train_val_overlap_images": test_loader.train_val_overlap,
                "predictions": _save_test_predictions(output, recorded, test_loader, test_metrics),
            })
            test_macro_f1 = test_metrics["macro_f1"]

        status.update(state="completed", epoch=len(history),
                      updated_at=datetime.now(timezone.utc).isoformat(), error=None)
        _atomic_json(status_path, status)
        print(f"validation_macro_f1={best['macro_f1']:.6f}"
              + (f" test_macro_f1={test_macro_f1:.6f}" if test_macro_f1 is not None else "")
              + f" output={output}")
        return history, best
    except BaseException as exc:
        status.update(state="failed", updated_at=datetime.now(timezone.utc).isoformat(),
                      error="".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
        _atomic_json(status_path, status)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train one fixed genome, search run, or allowlisted torchvision model.")
    parser.add_argument("--base-config", type=Path, required=True,
                        help="Base experiment YAML (read-only)")
    parser.add_argument("--protocol-config", type=Path, required=True,
                        help="Protocol overlay YAML")
    parser.add_argument("--model", required=True,
                        help="genome:stem,s1,s2,s3,s4 | run:<run_dir> | torchvision:<name> | timm:<name>")
    parser.add_argument("--seed", type=int, required=True, help="Training RNG seed")
    parser.add_argument("--output", type=Path, required=True, help="Output/recovery directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="Training device (default: cuda)")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Explicitly evaluate the held-out test partition after training")
    parser.add_argument("--allow-retest", action="store_true",
                        help="Override the test-once guard and record the repeated evaluation")
    parser.add_argument("--test-log", type=Path,
                        default=ROOT / "experiments" / "v11" / "test_access_log.jsonl",
                        help="Append-only test-access log")
    parser.add_argument("--skip-latency", action="store_true",
                        help="Skip latency measurements while still computing MACs/FLOPs")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
