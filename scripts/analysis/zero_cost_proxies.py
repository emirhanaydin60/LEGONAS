"""Compute zero-cost proxies for the fixed CIFAR-10 training batch."""

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nas.data import loaders
from nas.models import HybridClassifier, resolve_model_config
from nas.search_space import Genome

PROXIES = ("grad_norm", "snip", "synflow", "naswot", "zico")
ACTIVATIONS = (
    nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.GELU, nn.SiLU, nn.Hardswish,
    nn.Hardsigmoid, nn.Sigmoid, nn.Tanh, nn.PReLU,
)
RESULT_FIELDS = (
    "evaluation_id", "stem", "stage1", "stage2", "stage3", "stage4",
    "init_seed", *PROXIES, "parameters", "flops", "batch_size", "device",
    "duration_seconds",
)
EPS = 1e-8


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_model(genome, model_config, device, seed):
    _seed_everything(seed)
    return HybridClassifier(genome, 10, model_config).to(device)


def _gradient_scores(model, images, labels):
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(images)
    nn.functional.cross_entropy(logits, labels).backward()
    grad_norm = 0.0
    snip = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            grad_norm += torch.linalg.vector_norm(parameter.grad).item()
            snip += (parameter.detach() * parameter.grad).abs().sum().item()
    return grad_norm, snip


def _synflow_score(genome, model_config, device, seed):
    model = _make_model(genome, model_config, device, seed).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.abs_()
    model.eval()
    model.zero_grad(set_to_none=True)
    inputs = torch.ones((1, 3, 224, 224), dtype=torch.float64, device=device)
    model(inputs).sum().backward()
    score = sum(
        (parameter * parameter.grad).sum().item()
        for parameter in model.parameters()
        if parameter.grad is not None
    )
    return score


def _naswot_score(model, images):
    codes = []
    handles = []

    def capture_input(_module, inputs):
        if not inputs or not isinstance(inputs[0], torch.Tensor):
            return
        activation = inputs[0]
        codes.append((activation.detach() > 0).reshape(activation.shape[0], -1))

    for module in model.modules():
        if isinstance(module, ACTIVATIONS):
            handles.append(module.register_forward_pre_hook(capture_input))
    try:
        model.train()
        with torch.no_grad():
            model(images)
    finally:
        for handle in handles:
            handle.remove()
    if not codes:
        raise RuntimeError("NASWOT found no supported activation modules")
    binary = torch.cat(codes, dim=1).to(dtype=torch.float64)
    kernel = binary @ binary.T + (1.0 - binary) @ (1.0 - binary).T
    return torch.linalg.slogdet(kernel)[1].item()


def _zico_score(model, images, labels):
    chunks = torch.tensor_split(images, 2, dim=0)
    label_chunks = torch.tensor_split(labels, 2, dim=0)
    if any(chunk.shape[0] == 0 for chunk in chunks):
        raise ValueError("ZiCo requires a batch with at least two examples")
    model.train()
    tracked = [
        (module, module.weight)
        for module in model.modules()
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Linear))
        and module.weight is not None
    ]
    gradients = {id(weight): [] for _, weight in tracked}
    for batch, targets in zip(chunks, label_chunks):
        model.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(batch), targets).backward()
        for _, weight in tracked:
            if weight.grad is None:
                gradients[id(weight)].append(torch.zeros_like(weight))
            else:
                gradients[id(weight)].append(weight.grad.detach().clone())

    layer_logs = []
    for _, weight in tracked:
        stacked = torch.stack(gradients[id(weight)], dim=0)
        mean_abs = stacked.abs().mean(dim=0)
        std = stacked.std(dim=0, unbiased=True)
        nsr = (mean_abs / (std + EPS)).sum()
        layer_logs.append(torch.log(nsr).item())
    return sum(layer_logs)


def calculate_proxies(genome, model_config, images, labels, seed, device="cpu"):
    """Return all five proxy values for a fresh model initialization."""
    images = images.to(device)
    labels = labels.to(device)
    model = _make_model(genome, model_config, device, seed)
    grad_norm, snip = _gradient_scores(model, images, labels)
    naswot = _naswot_score(model, images)
    zico = _zico_score(model, images, labels)
    synflow = _synflow_score(genome, model_config, device, seed)
    return {
        "grad_norm": grad_norm,
        "snip": snip,
        "synflow": synflow,
        "naswot": naswot,
        "zico": zico,
    }


def _load_yaml(path):
    with Path(path).open("r", encoding="utf-8") as file:
        value = yaml.safe_load(file)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return value


def _read_candidates(path, limit):
    with Path(path).open("r", newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    required = {
        "evaluation_id", "stem", "stage1", "stage2", "stage3", "stage4",
        "macro_f1", "parameters", "flops",
    }
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Candidates CSV must include {sorted(required)}")
    unique = []
    seen_genomes = set()
    for row in rows:
        values = tuple(row[name] for name in ("stem", "stage1", "stage2", "stage3", "stage4"))
        if values in seen_genomes:
            continue
        seen_genomes.add(values)
        unique.append(row)
    return unique[:limit] if limit is not None else unique


def _fixed_batch(dataset_config, batch_size):
    data_config = dict(dataset_config)
    data_config["batch_size"] = batch_size
    data_config["horizontal_flip"] = False  # proxies score un-augmented training images
    if "root" in data_config:
        root = Path(data_config["root"])
        if not root.is_absolute():
            data_config["root"] = str(ROOT / root)
    _seed_everything(0)
    train_loader, _ = loaders(data_config, seed=0)
    images, labels = next(iter(train_loader))
    digest = hashlib.sha256()
    digest.update(str(tuple(images.shape)).encode("ascii"))
    digest.update(str(images.dtype).encode("ascii"))
    digest.update(images.contiguous().numpy().tobytes())
    digest.update(labels.contiguous().numpy().tobytes())
    return images, labels, digest.hexdigest()


def _check_evolution_model_config(config, warnings):
    experiment_root = ROOT / "experiments" / "cifar10_nas_fullscale_nsga2_seed11"
    configs = sorted(experiment_root.glob("evolution/**/config.yaml"))
    if not configs:
        warnings.append("Evolution config not found; model config comparison was skipped.")
        return
    try:
        evolution_config = _load_yaml(configs[0])
        if evolution_config.get("model") != config.get("model"):
            warnings.append(
                f"Evolution model config differs from NSGA-II config: {configs[0]}"
            )
    except Exception as exc:
        warnings.append(f"Could not compare Evolution model config: {exc}")


def _append_rows(path, rows):
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)
        file.flush()


def _append_error(path, row):
    fields = ("timestamp", "evaluation_id", "genome", "init_seeds", "error")
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        file.flush()


def _read_completed(path):
    if not path.exists():
        return set()
    with path.open("r", newline="", encoding="utf-8") as file:
        return {
            (row["evaluation_id"], int(row["init_seed"]))
            for row in csv.DictReader(file)
        }


def _aggregate_and_correlate(candidates, rows):
    by_id = {}
    for row in rows:
        by_id.setdefault(row["evaluation_id"], []).append(row)
    measures = (*PROXIES, "parameters", "flops")
    correlations = []
    aggregates = {}
    for candidate in candidates:
        eval_id = candidate["evaluation_id"]
        candidate_rows = by_id.get(eval_id, [])
        if not candidate_rows:
            continue
        target = float(candidate["macro_f1"])
        for measure in measures:
            values = []
            if measure in PROXIES:
                values = [
                    float(row[measure]) for row in candidate_rows
                    if _is_finite(row.get(measure))
                ]
            else:
                values = [float(candidate[measure])]
            if not values:
                continue
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            aggregates.setdefault(measure, []).append(
                (eval_id, mean, std, target)
            )

    for measure in measures:
        values = aggregates.get(measure, [])
        n = len(values)
        x = np.asarray([item[1] for item in values], dtype=float)
        y = np.asarray([item[3] for item in values], dtype=float)
        if n >= 2:
            rho, rho_p = spearmanr(x, y)
            tau, _ = kendalltau(x, y)
            k = max(1, int(math.ceil(0.1 * n)))
            if measure in ("parameters", "flops"):
                proxy_top = set(np.argsort(x, kind="stable")[:k])
            else:
                proxy_top = set(np.argsort(-x, kind="stable")[:k])
            target_top = set(np.argsort(-y, kind="stable")[:k])
            overlap = len(proxy_top & target_top) / k
            rho = float(rho) if np.isfinite(rho) else None
            rho_p = float(rho_p) if np.isfinite(rho_p) else None
            tau = float(tau) if np.isfinite(tau) else None
        else:
            rho = rho_p = tau = overlap = None
        correlations.append({
            "proxy": measure,
            "spearman": rho,
            "spearman_p": rho_p,
            "kendall": tau,
            "top10pct_overlap": overlap,
            "n": n,
        })
    return correlations, aggregates


def _is_finite(value):
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _write_readme(path, args, candidate_count, seed_count):
    path.write_text(
        f"""# Zero-cost proxy analysis

Processed {candidate_count} unique genome(s) from the CSV order
{"(limited run; correlations use only these selected genomes)" if args.limit is not None else "(full candidate list)"}.
Initialization seeds: {list(range(args.init_seeds))}. The shared training batch has
size {args.batch_size}, was selected with data-loader seed 0, and is recorded by
SHA-256 in `run_settings.json`. The same fixed training batch is used for every genome.
No training loop is run and no test partition is opened.

## Conventions and adaptations

- `grad_norm`: CE loss followed by backward; sum of per-parameter L2 gradient norms.
- `snip`: CE loss followed by backward; sum of `|w * g|` over all parameters,
  including biases and normalization affine parameters.
- `synflow`: absolute value of all parameters (including BN affine parameters),
  double precision, all-one `[1, 3, 224, 224]` input, `eval()` mode, and the sum of
  logits. BatchNorm running statistics are used unchanged in eval mode; they are not
  recomputed. Score is `sum(theta * grad(theta))`.
- `naswot`: `train()` mode with batch-statistics BatchNorm and no gradients. Hooks
  collect the input to each ReLU/ReLU6/LeakyReLU/GELU/SiLU/Hardswish/Hardsigmoid/
  Sigmoid/Tanh/PReLU module and subclasses. **NASWOT adaptation: sign-of-input codes
  for non-ReLU activations**: `c = (input > 0)`. Codes are flattened per example and
  concatenated; `K = c c^T + (1-c)(1-c)^T`; score is `slogdet(K).logabsdet`.
- `zico`: the fixed batch is split into two contiguous sub-batches (M=2; a batch of
  two gives two one-example batches). For every Conv/Linear weight tensor `l`, with
  bias and BN excluded, `nsr_l = sum_theta(mean_m(|g_theta|) /
  (std_m(g_theta) + 1e-8))`, where `std` is sample standard deviation across the two
  batches; score is `sum_l log(nsr_l)`. Whether this exact aggregation is identical
  to the full paper definition is **belirsiz**.

Candidate `parameters` and `flops` are copied unchanged from the input CSV. Across
initialization seeds, each proxy is summarized by its mean and sample standard
deviation (zero for a single seed). Correlation is computed against final validation
Macro-F1: Spearman, Kendall tau, and top-10% overlap (intersection divided by
`ceil(0.1*n)`). For parameters/FLOPs, the low-cost end is treated as the proxy's
top set. Non-finite scores are kept as NaN and logged in `summary.json`; failed
genomes are recorded in `errors.csv`.

## Sources

- Abdelfattah et al., ICLR 2021, "Zero-Cost Proxies for Lightweight NAS".
- Mellor et al., ICML 2021, "Neural Architecture Search without Training".
- Li et al., ICLR 2023 (ZiCo).
""",
        encoding="utf-8",
    )


def finalize_results(output, candidates, args, started_at, warnings):
    """Aggregate saved proxy rows and write correlation/report outputs."""
    proxies_path = output / "proxies.csv"
    with proxies_path.open("r", newline="", encoding="utf-8") as file:
        stored_rows = list(csv.DictReader(file))
    selected_ids = {row["evaluation_id"] for row in candidates}
    rows = [row for row in stored_rows if row["evaluation_id"] in selected_ids]
    correlations, aggregates = _aggregate_and_correlate(candidates, rows)

    correlation_path = output / "correlations.csv"
    with correlation_path.open("w", newline="", encoding="utf-8") as file:
        fields = ("proxy", "spearman", "spearman_p", "kendall", "top10pct_overlap", "n")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(correlations)

    per_genome_seconds = {}
    seed_counts = {}
    for row in rows:
        eval_id = row["evaluation_id"]
        per_genome_seconds[eval_id] = per_genome_seconds.get(eval_id, 0.0) + float(
            row["duration_seconds"]
        )
        seed_counts[eval_id] = seed_counts.get(eval_id, 0) + 1
    proxy_summary = {}
    for result in correlations:
        measure = result["proxy"]
        proxy_summary[measure] = {
            **result,
            "candidate_count": result["n"],
            "init_seed_count": int(np.median(list(seed_counts.values())))
            if seed_counts and measure in PROXIES else (
                int(np.median(list(seed_counts.values()))) if seed_counts else 0
            ),
            "candidate_values": {
                eval_id: {"mean": mean, "std": std}
                for eval_id, mean, std, _ in aggregates.get(measure, [])
            },
        }
    total_proxy_seconds = sum(per_genome_seconds.values())
    summary = {
        "correlations": proxy_summary,
        "candidate_count": len(per_genome_seconds),
        "selected_candidate_count": len(candidates),
        "init_seeds": list(range(args.init_seeds)),
        "total_proxy_duration_seconds": total_proxy_seconds,
        "mean_genome_duration_seconds": (
            total_proxy_seconds / len(per_genome_seconds) if per_genome_seconds else 0.0
        ),
        "genome_duration_seconds": per_genome_seconds,
        "batch_size": args.batch_size,
        "batch_seed": 0,
        "device": args.device,
        "limit": args.limit,
        "limited_run": args.limit is not None,
        "warnings": warnings,
        "run_elapsed_seconds": time.perf_counter() - started_at,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
    )
    _write_readme(output / "README.md", args, len(candidates), args.init_seeds)
    return summary


def run(args):
    started_at = time.perf_counter()
    warnings = []
    candidates = _read_candidates(args.candidates, args.limit)
    config = _load_yaml(args.config)
    if "dataset" not in config or "model" not in config:
        raise ValueError("Config must contain dataset and model sections")
    model_config = resolve_model_config(config["model"])
    _check_evolution_model_config(config, warnings)
    images, labels, batch_hash = _fixed_batch(config["dataset"], args.batch_size)
    settings = {
        "batch_size": args.batch_size,
        "init_seeds": list(range(args.init_seeds)),
        "batch_seed": 0,
        "device": args.device,
        "config_path": str(Path(args.config).resolve()),
        "candidates_path": str(Path(args.candidates).resolve()),
        "torch_version": torch.__version__,
        "batch_sha256": batch_hash,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    settings_path = args.output / "run_settings.json"
    if settings_path.exists():
        existing = json.loads(settings_path.read_text(encoding="utf-8"))
        if existing != settings:
            raise RuntimeError("Existing run_settings.json differs; refusing mixed results")
    else:
        settings_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    results_path = args.output / "proxies.csv"
    errors_path = args.output / "errors.csv"
    completed = _read_completed(results_path)
    for candidate in candidates:
        eval_id = candidate["evaluation_id"]
        genome = Genome(*(candidate[name] for name in ("stem", "stage1", "stage2", "stage3", "stage4")))
        pending = [seed for seed in range(args.init_seeds) if (eval_id, seed) not in completed]
        if not pending:
            continue
        genome_rows = []
        try:
            for seed in pending:
                seed_started = time.perf_counter()
                scores = calculate_proxies(
                    genome, model_config, images, labels, seed, args.device
                )
                bad_scores = []
                for name, value in scores.items():
                    if not _is_finite(value):
                        scores[name] = float("nan")
                        bad_scores.append(name)
                if bad_scores:
                    warning = (
                        f"{eval_id} seed {seed}: non-finite proxy values "
                        f"{', '.join(bad_scores)} stored as NaN"
                    )
                    warnings.append(warning)
                    print(f"WARNING: {warning}", file=sys.stderr)
                genome_rows.append({
                    "evaluation_id": eval_id,
                    **dict(zip(("stem", "stage1", "stage2", "stage3", "stage4"), genome.values())),
                    "init_seed": seed,
                    **scores,
                    "parameters": candidate["parameters"],
                    "flops": candidate["flops"],
                    "batch_size": args.batch_size,
                    "device": args.device,
                    "duration_seconds": time.perf_counter() - seed_started,
                })
            _append_rows(results_path, genome_rows)
            completed.update((eval_id, int(row["init_seed"])) for row in genome_rows)
            genome_duration = sum(float(row["duration_seconds"]) for row in genome_rows)
            print(f"{eval_id}: {genome_duration:.3f}s for {len(genome_rows)} initialization(s)")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            print(f"ERROR: {eval_id}: {error}", file=sys.stderr)
            _append_error(errors_path, {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "evaluation_id": eval_id,
                "genome": "|".join(genome.values()),
                "init_seeds": "|".join(map(str, pending)),
                "error": error,
            })

    summary = finalize_results(args.output, candidates, args, started_at, warnings)
    print(
        f"Processed {summary['candidate_count']}/{summary['selected_candidate_count']} "
        f"genomes; mean {summary['mean_genome_duration_seconds']:.3f}s/genome"
    )
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--init-seeds", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.init_seeds < 1:
        parser.error("--init-seeds must be positive")
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2 for ZiCo")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    try:
        run(args)
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
