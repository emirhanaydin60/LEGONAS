"""GPU preflight for the v1.1 queue: one deterministic training step per model.

Runs forward, backward and an AdamW step at batch 32, 224x224 with
torch.use_deterministic_algorithms(True) (as in the search protocol) for every
baseline and finalist, on random tensors (no dataset access). Writes
<output>/gpu_smoke.json; exits non-zero if any model fails.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import train_fixed  # noqa: E402
from nas.training import seed_everything  # noqa: E402
import v11_queue  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", default="configs/v11/queue.yaml")
    parser.add_argument("--base-config", default="configs/cifar10_nsga2_fullscale.yaml")
    parser.add_argument("--output", default="experiments/v11/gpu_smoke")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    queue = yaml.safe_load((ROOT / args.queue).read_text(encoding="utf-8"))
    config = yaml.safe_load((ROOT / args.base_config).read_text(encoding="utf-8"))
    models = []
    for phase in queue["phases"].values():
        for step in phase["steps"]:
            if step["kind"] == "train_fixed":
                models += (v11_queue.finalist_models(step["models_from"])
                           if "models_from" in step else step["models"])
    models = list(dict.fromkeys(models))
    device = torch.device(args.device)
    results, failed = {}, 0
    for spec in models:
        start = time.perf_counter()
        try:
            seed_everything(11, True)
            model = train_fixed._load_model(spec, config).to(device).train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            inputs = torch.randn(32, 3, 224, 224, device=device)
            targets = torch.randint(0, 10, (32,), device=device)
            loss = torch.nn.functional.cross_entropy(model(inputs), targets)
            loss.backward()
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
                peak = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            else:
                peak = None
            results[spec] = {"ok": True, "loss": float(loss), "seconds": time.perf_counter() - start,
                             "peak_gpu_allocated_bytes": peak}
        except Exception as exc:  # report every model, then fail
            failed += 1
            results[spec] = {"ok": False, "error": repr(exc)}
        print(spec, results[spec], flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    name = "gpu_smoke.json" if not failed else "gpu_smoke_failed.json"
    (output / name).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
