"""Fixed-budget from-scratch training and validation."""

import random
import os
import copy
import hashlib
import io
import logging
import math
import pickle
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from .evaluation import classification_metrics
from .cache import _atomic_temp, _replace_with_retry, backup_file
from .checkpoint import archive_snapshot
from .losses import make_loss, resolve_loss

LOG = logging.getLogger(__name__)


def seed_everything(seed, deterministic=True):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, device, classes, loss_fn, optimizer=None,
              mixed_precision=False, scaler=None, max_grad_norm=None):
    device = torch.device(device)
    if mixed_precision and device.type != "cuda":
        raise ValueError("Mixed precision is supported only on CUDA")
    train = optimizer is not None
    model.train(train)
    confusion = torch.zeros(classes, classes, dtype=torch.int64)
    loss_sum = 0.0
    denominator = 0.0
    with torch.set_grad_enabled(train):
        for x, target in loader:
            x, target = x.to(device), target.to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=mixed_precision):
                logits = model(x)
                loss = loss_fn(logits, target)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss during training or evaluation")
            if train:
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
            weight = (float(loss_fn.weight[target].sum()) if loss_fn.weight is not None
                      else target.numel())
            loss_sum += loss.item() if loss_fn.reduction == "sum" else loss.item() * weight
            denominator += weight
            indices = (target * classes + logits.argmax(1)).detach().cpu()
            confusion += torch.bincount(indices, minlength=classes * classes).reshape(classes, classes)
    if denominator <= 0:
        raise ValueError("Empty dataset or zero loss weights")
    return {"loss": loss_sum if loss_fn.reduction == "sum" else loss_sum / denominator,
            **classification_metrics(confusion),
            "confusion_matrix": confusion.tolist()}


def _atomic_torch_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = _atomic_temp(path)
    try:
        with os.fdopen(fd, "wb") as file:
            torch.save(value, file)
            file.flush()
            os.fsync(file.fileno())
        _replace_with_retry(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _save_recovery(value, path):
    path = Path(path)
    backup_file(path)
    buffer = io.BytesIO()
    torch.save(value, buffer)
    payload = buffer.getvalue()
    _atomic_torch_save({"version": 1, "sha256": hashlib.sha256(payload).hexdigest(),
                        "payload": payload}, path)


def load_training_recovery(path):
    path = Path(path)
    backup = path.with_name(path.name + ".bak")
    failures = (OSError, EOFError, RuntimeError, ValueError, KeyError, TypeError,
                pickle.UnpicklingError, zipfile.BadZipFile)

    def load(candidate):
        envelope = torch.load(candidate, map_location="cpu", weights_only=True)
        payload = envelope["payload"]
        if (envelope["version"] != 1 or not isinstance(payload, bytes)
                or hashlib.sha256(payload).hexdigest() != envelope["sha256"]):
            raise ValueError("Training recovery checksum mismatch")
        return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True), envelope

    try:
        return load(path)[0]
    except failures as exc:
        if not backup.is_file():
            raise ValueError(f"Training recovery checkpoint is corrupt: {path}") from exc
        LOG.warning("Training recovery checkpoint %s is corrupt; checking backup: %s", path, exc)
        try:
            state, envelope = load(backup)
        except failures as backup_exc:
            raise ValueError(f"Training recovery checkpoint and backup are corrupt: {path}") from backup_exc
        _atomic_torch_save(envelope, path)
        return state


def _rng_state(loader):
    numpy_state = np.random.get_state()
    generator = getattr(loader, "generator", None)
    return {"python": random.getstate(),
            "numpy": [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]],
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "loader": generator.get_state() if generator is not None else None}


def _restore_rng(state, loader):
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype=np.uint32),
                         numpy_state[2], numpy_state[3], numpy_state[4]))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Recovery CUDA RNG state is incompatible with this environment")
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda"]])
    generator = getattr(loader, "generator", None)
    if state["loader"] is not None:
        if generator is None:
            raise ValueError("Recovery requires the original training loader generator")
        generator.set_state(state["loader"].cpu())


def train(model, train_loader, val_loader, config, device, checkpoint_path, loss_config=None,
          recovery_path=None, recovery_identity=None, checkpoint_options=None, on_epoch_checkpoint=None,
          checkpoint_metadata=None):
    epochs = int(config["epochs"])
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if loss_config is None:
        loss_config = resolve_loss({}, config, train_loader, model.head.out_features)
    loss_fn = make_loss(loss_config, device)
    mixed_precision = config.get("mixed_precision", False)
    if mixed_precision and (torch.device(device).type != "cuda" or not torch.cuda.is_available()):
        raise ValueError("Mixed precision requires an available CUDA device")
    scaler = torch.amp.GradScaler("cuda") if mixed_precision else None
    max_grad_norm = config.get("max_grad_norm")
    optimizer_spec = config.get("optimizer", {"name": "adamw"})
    optimizer_options = {"lr": float(config["learning_rate"]),
                         "weight_decay": float(config.get("weight_decay", 0))}
    if optimizer_spec["name"] == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_options)
    elif optimizer_spec["name"] == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), momentum=float(optimizer_spec.get("momentum", 0)),
                                    **optimizer_options)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_spec['name']}")
    checkpoint_monitor = config.get("checkpoint_monitor", "validation_macro_f1")
    checkpoint_metric = {
        "validation_loss": "loss",
        "validation_macro_f1": "macro_f1",
    }.get(checkpoint_monitor)
    if checkpoint_metric is None:
        raise ValueError(f"Unknown checkpoint monitor: {checkpoint_monitor}")
    checkpoint_mode = "min" if checkpoint_metric == "loss" else "max"
    scheduler_spec = config.get("scheduler", {"name": "none"})
    scheduler = None
    if scheduler_spec["name"] == "plateau":
        monitor = scheduler_spec.get("monitor", "validation_loss")
        if monitor not in ("validation_loss", "validation_macro_f1"):
            raise ValueError(f"Unknown scheduler monitor: {monitor}")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min" if monitor == "validation_loss" else "max",
            factor=float(scheduler_spec.get("factor", .1)),
            patience=int(scheduler_spec.get("patience", 10)),
            threshold=float(scheduler_spec.get("threshold", .0001)),
            min_lr=float(scheduler_spec.get("min_lr", 0)))
    elif scheduler_spec["name"] != "none":
        raise ValueError(f"Unknown scheduler: {scheduler_spec['name']}")
    early_spec = config.get("early_stopping")
    if early_spec is None:
        patience = config.get("early_stopping_patience")
        early_monitor = "macro_f1"
        early_mode = "max"
        early_min_delta = 0.0
    else:
        patience = early_spec.get("patience", 5) if early_spec["enabled"] else None
        early_monitor = {"validation_loss": "loss", "validation_macro_f1": "macro_f1"}.get(
            early_spec.get("monitor", "validation_macro_f1"))
        if early_monitor is None:
            raise ValueError("Unsupported early stopping monitor")
        early_mode = "min" if early_monitor == "loss" else "max"
        early_min_delta = float(early_spec.get("min_delta", 0.0))
        if early_spec.get("mode", early_mode) != early_mode:
            raise ValueError("Early stopping mode conflicts with monitor")
    if not math.isfinite(early_min_delta) or early_min_delta < 0:
        raise ValueError("early_stopping.min_delta must be finite and nonnegative")
    if patience is not None and (not isinstance(patience, int) or patience < 1):
        raise ValueError("early_stopping_patience must be a positive integer or null")
    validation_frequency = config.get("validation_frequency", 1)
    if (isinstance(validation_frequency, bool) or not isinstance(validation_frequency, int)
            or validation_frequency < 1):
        raise ValueError("validation_frequency must be a positive integer")
    if recovery_path is not None and not recovery_identity:
        raise ValueError("Recovery identity is required when recovery is enabled")
    history, best, stale, first_epoch, best_checkpoint, early_best = [], None, 0, 0, None, None
    elapsed_before = 0.0
    if recovery_path is not None and Path(recovery_path).exists():
        recovery = load_training_recovery(recovery_path)
        if recovery["version"] != 1 or recovery["identity"] != recovery_identity:
            raise ValueError("Training recovery checkpoint identity mismatch")
        if recovery["config"] != config or recovery["loss_config"] != loss_config:
            raise ValueError("Training recovery configuration mismatch")
        model.load_state_dict(recovery["model"])
        optimizer.load_state_dict(recovery["optimizer"])
        if scheduler is not None:
            if recovery.get("scheduler") is None:
                raise ValueError("Training recovery is missing scheduler state")
            scheduler.load_state_dict(recovery["scheduler"])
        elif recovery.get("scheduler") is not None:
            raise ValueError("Training recovery scheduler is incompatible")
        if scaler is not None:
            if recovery.get("scaler") is None:
                raise ValueError("Training recovery is missing AMP scaler state")
            scaler.load_state_dict(recovery["scaler"])
        elif recovery.get("scaler") is not None:
            raise ValueError("Training recovery AMP state is incompatible")
        history, best, stale = recovery["history"], recovery["best"], recovery["stale"]
        early_best = recovery["early_best"]
        first_epoch, best_checkpoint = recovery["next_epoch"], recovery["best_checkpoint"]
        elapsed_before = recovery["training_seconds"]
        if (first_epoch < 1 or first_epoch > epochs or len(history) != first_epoch
                or (first_epoch == epochs and best_checkpoint is None)):
            raise ValueError("Invalid training recovery progress")
        _restore_rng(recovery["rng"], train_loader)
    started = time.perf_counter()
    last_archive = started
    checkpoint_options = checkpoint_options or {}
    remaining = range(first_epoch, epochs) if patience is None or stale < patience else ()
    for epoch in remaining:
        train_metrics = run_epoch(model, train_loader, device, model.head.out_features,
                                  loss_fn, optimizer, mixed_precision=mixed_precision,
                                  scaler=scaler, max_grad_norm=max_grad_norm)
        learning_rate_used = optimizer.param_groups[0]["lr"]
        validate = (epoch + 1) % validation_frequency == 0 or epoch + 1 == epochs
        val_metrics = (run_epoch(model, val_loader, device, model.head.out_features, loss_fn,
                                 mixed_precision=mixed_precision) if validate else None)
        learning_rate_next = learning_rate_used
        learning_rate_changed = False
        if val_metrics is not None:
            checkpoint_value = val_metrics[checkpoint_metric]
            checkpoint_improved = (
                best is None or
                (checkpoint_value < best[checkpoint_metric] if checkpoint_mode == "min"
                 else checkpoint_value > best[checkpoint_metric]))
            if checkpoint_improved:
                best = val_metrics.copy()
                best_checkpoint = copy.deepcopy({"epoch": epoch + 1, "model": model.state_dict(),
                                                 "optimizer": optimizer.state_dict(), "validation": best,
                                                 "checkpoint_monitor": checkpoint_monitor,
                                                 "checkpoint_value": checkpoint_value})
                if checkpoint_metadata is not None:
                    best_checkpoint["architecture_metadata"] = copy.deepcopy(checkpoint_metadata)
                _atomic_torch_save(best_checkpoint, checkpoint_path)
                LOG.info(
                    "Checkpoint updated at epoch %d: monitor=%s value=%.8g "
                    "best_validation_loss=%.8g",
                    epoch + 1, checkpoint_monitor, checkpoint_value, best["loss"])
            value = val_metrics[early_monitor]
            improved = (early_best is None or
                        (value < early_best - early_min_delta if early_mode == "min"
                         else value > early_best + early_min_delta))
            if improved:
                early_best, stale = value, 0
            else:
                stale += 1
            previous_learning_rate = optimizer.param_groups[0]["lr"]
            if scheduler is not None:
                scheduler.step(val_metrics["loss" if monitor == "validation_loss" else "macro_f1"])
            current_learning_rate = optimizer.param_groups[0]["lr"]
            learning_rate_next = current_learning_rate
            learning_rate_changed = current_learning_rate != previous_learning_rate
            if learning_rate_changed:
                LOG.info("Scheduler changed learning rate at epoch %d: %.8g -> %.8g",
                         epoch + 1, previous_learning_rate, current_learning_rate)
            LOG.info(
                "Validation epoch %d: val_loss=%.8g early_stopping_monitor=%s "
                "early_stopping_best=%.8g counter=%d/%s checkpoint_epoch=%s "
                "best_validation_loss=%.8g learning_rate=%.8g",
                epoch + 1, val_metrics["loss"], early_monitor,
                early_best if early_best is not None else float("nan"), stale, patience,
                best_checkpoint["epoch"] if best_checkpoint is not None else None,
                best["loss"] if best is not None else float("nan"),
                current_learning_rate)
        history.append({
            "epoch": epoch + 1,
            "train": train_metrics,
            "validation": val_metrics,
            "learning_rate": learning_rate_used,
            "next_learning_rate": learning_rate_next,
            "learning_rate_changed": learning_rate_changed,
            "checkpoint_monitor": checkpoint_monitor,
            "checkpoint_epoch": (
                best_checkpoint["epoch"] if best_checkpoint is not None else None),
            "best_validation_loss": best["loss"] if best is not None else None,
            "early_stopping_counter": stale,
            "early_stopping_best": early_best,
            "early_stopping_patience": patience,
        })
        if recovery_path is not None:
            _save_recovery({"version": 1, "identity": recovery_identity,
                            "config": config, "loss_config": loss_config,
                            "next_epoch": epoch + 1, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict() if scheduler is not None else None,
                            "scaler": scaler.state_dict() if scaler is not None else None,
                            "history": history,
                            "best": best, "stale": stale, "early_best": early_best,
                            "best_checkpoint": best_checkpoint,
                            "rng": _rng_state(train_loader),
                            "training_seconds": elapsed_before + time.perf_counter() - started},
                           recovery_path)
            interval = checkpoint_options.get("archive_interval_seconds")
            now = time.perf_counter()
            if ((epoch + 1) % checkpoint_options.get("archive_every_epochs", 1) == 0
                    or (interval is not None and now - last_archive >= interval)):
                archive_snapshot(recovery_path, epoch + 1, checkpoint_options.get("retention", 2))
                last_archive = now
            if on_epoch_checkpoint is not None:
                on_epoch_checkpoint()
        if patience is not None and stale >= patience:
            LOG.info(
                "CNN Early Stopping triggered at epoch %d: monitor=%s best=%.8g "
                "counter=%d/%d",
                epoch + 1, early_monitor, early_best, stale, patience)
            break
    if best_checkpoint is not None:
        _atomic_torch_save(best_checkpoint, checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return history, best
