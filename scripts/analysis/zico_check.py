"""Re-compute ZiCo exactly as the authors' reference code does and compare.

Reference: SLDGroup/ZiCo, ZeroShotProxy/compute_zico.py (Li et al., ICLR 2023).
Differences of our first implementation (scripts/analysis/zero_cost_proxies.py) to it:
  1. std across batches: reference np.std (population, ddof=0); ours unbiased (ddof=1).
     With two batches this multiplies every ratio by 1/sqrt(2), i.e. subtracts
     L*ln(sqrt 2) from the score, where L = number of Conv/Linear layers. L differs
     between genomes, so the ranking can change.
  2. reference drops entries whose std is exactly 0; ours divides by (std + 1e-8),
     so identical gradients with non-zero mean give ~1e8-sized terms.
  3. reference skips a layer whose sum is 0; ours would take log(0).
  4. reference uses whole loader batches; ours split one batch of 64 into 2 x 32.
This script computes, per genome and init seed, the reference score on
  - "ref_2x32": the same fixed 64-image batch split in two (isolates items 1-3);
  - "ref_2x64": a 128-image fixed batch split in two (also item 4), seed 0 only;
plus L, the number of entries with zero std, and our old formula for a consistency check.
CPU only; run with CUDA hidden while another job uses the GPU. Resumable.
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "scripts" / "analysis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from nas.models import resolve_model_config  # noqa: E402
from nas.search_space import Genome  # noqa: E402
import zero_cost_proxies as zcp  # noqa: E402

FIELDS = ("evaluation_id", "variant", "init_seed", "zico_ref", "zico_old_formula",
          "layers", "zero_std_entries", "seconds")


def layer_gradients(model, images, labels):
    chunks = torch.tensor_split(images, 2, dim=0)
    label_chunks = torch.tensor_split(labels, 2, dim=0)
    model.train()
    layers = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    grads = {id(m): [] for m in layers}
    for batch, target in zip(chunks, label_chunks):
        model.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(batch), target).backward()
        for m in layers:
            g = m.weight.grad
            grads[id(m)].append(torch.zeros_like(m.weight).reshape(-1) if g is None
                                else g.detach().reshape(-1).clone())
    return [torch.stack(grads[id(m)]).double().numpy() for m in layers]


def reference_zico(per_layer):
    score, zero_std = 0.0, 0
    for g in per_layer:
        std = np.std(g, axis=0)
        nonzero = np.nonzero(std)[0]
        zero_std += int(std.size - nonzero.size)
        mean_abs = np.mean(np.abs(g), axis=0)
        total = np.sum(mean_abs[nonzero] / std[nonzero])
        if total != 0:
            score += math.log(total)
    return score, zero_std


def old_formula(per_layer):
    score = 0.0
    for g in per_layer:
        mean_abs = np.abs(g).mean(axis=0)
        std = g.std(axis=0, ddof=1)
        score += math.log((mean_abs / (std + zcp.EPS)).sum())
    return score


def done_keys(path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as f:
        return {(r["evaluation_id"], r["variant"], int(r["init_seed"])) for r in csv.DictReader(f)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidates", default="docs/reports/v1_cifar10_seed11/candidates_unique.csv")
    parser.add_argument("--config", default="configs/cifar10_nsga2_fullscale.yaml")
    parser.add_argument("--output", default="docs/reports/v1_p1_zero_cost/zico_check/zico_ref.csv")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    candidates = zcp._read_candidates(args.candidates, args.limit)
    config = zcp._load_yaml(args.config)
    model_config = resolve_model_config(config["model"])
    batches = {"ref_2x32": zcp._fixed_batch(config["dataset"], 64)[:2],
               "ref_2x64": zcp._fixed_batch(config["dataset"], 128)[:2]}
    plan = [("ref_2x32", s) for s in range(args.seeds)] + [("ref_2x64", 0)]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)
    new_file = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, row in enumerate(candidates, 1):
            genome = Genome(*(row[k] for k in ("stem", "stage1", "stage2", "stage3", "stage4")))
            for variant, seed in plan:
                key = (row["evaluation_id"], variant, seed)
                if key in done:
                    continue
                start = time.perf_counter()
                images, labels = batches[variant]
                model = zcp._make_model(genome, model_config, "cpu", seed)
                per_layer = layer_gradients(model, images, labels)
                ref, zero_std = reference_zico(per_layer)
                writer.writerow({"evaluation_id": row["evaluation_id"], "variant": variant,
                                 "init_seed": seed, "zico_ref": ref,
                                 "zico_old_formula": old_formula(per_layer),
                                 "layers": len(per_layer), "zero_std_entries": zero_std,
                                 "seconds": round(time.perf_counter() - start, 2)})
                f.flush()
            print(f"{i}/{len(candidates)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
