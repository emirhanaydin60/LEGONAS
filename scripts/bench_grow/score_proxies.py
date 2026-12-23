"""Zero-cost proxy scores for every LEGONAS-Bench genome (no training, no test data).

Same definitions as scripts/analysis/zero_cost_proxies.py (batch of 64 training images, three
initialization seeds) plus the reference ZiCo of scripts/analysis/zico_check.py. Resumable.

    python -I scripts/bench_grow/score_proxies.py --candidates candidates.csv --output out.csv --shard 0/2
"""
import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for path in (ROOT, ROOT / "scripts" / "analysis"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from nas.models import resolve_model_config  # noqa: E402
from nas.search_space import Genome  # noqa: E402
import zero_cost_proxies as zcp  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
import zico_check  # noqa: E402

GENES = ("stem", "stage1", "stage2", "stage3", "stage4")
FIELDS = ("genome_id", "init_seed", *zcp.PROXIES, "zico_ref", "layers", "batch_sha256", "seconds")


def reference_zico(genome, model_config, images, labels, seed, device):
    model = zcp._make_model(genome, model_config, device, seed)
    model.train()
    layers = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    grads = [[] for _ in layers]
    for x, y in zip(torch.tensor_split(images, 2), torch.tensor_split(labels, 2)):
        model.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(x.to(device)), y.to(device)).backward()
        for store, m in zip(grads, layers):
            g = m.weight.grad
            store.append((torch.zeros_like(m.weight) if g is None else g.detach()).reshape(-1).cpu())
    per_layer = [torch.stack(g).double().numpy() for g in grads]
    return zico_check.reference_zico(per_layer)[0], len(layers)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--config", default="configs/cifar10_nsga2_fullscale.yaml")
    parser.add_argument("--data-root", default="datasets/cifar10")
    parser.add_argument("--output", required=True)
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    index, count = map(int, args.shard.split("/"))
    with open(args.candidates, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[index::count]
    config = zcp._load_yaml(args.config)
    model_config = resolve_model_config(config["model"])
    config["dataset"]["root"] = args.data_root
    images, labels, digest = zcp._fixed_batch(config["dataset"], 64)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open(newline="", encoding="utf-8") as f:
            done = {(r["genome_id"], int(r["init_seed"])) for r in csv.DictReader(f)}
    with out.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if not done:
            writer.writeheader()
        for n, row in enumerate(rows, 1):
            genome = Genome(*(row[g] for g in GENES))
            for seed in range(args.seeds):
                if (row["genome_id"], seed) in done:
                    continue
                start = time.perf_counter()
                scores = zcp.calculate_proxies(genome, model_config, images, labels, seed, args.device)
                ref, layers = reference_zico(genome, model_config, images, labels, seed, args.device)
                writer.writerow({"genome_id": row["genome_id"], "init_seed": seed, **scores,
                                 "zico_ref": ref, "layers": layers, "batch_sha256": digest,
                                 "seconds": round(time.perf_counter() - start, 3)})
                f.flush()
            if n % 25 == 0:
                print(f"{n}/{len(rows)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
