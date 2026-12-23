"""Finish the single test evaluation of a train_fixed.py run whose test step failed.

Use case (2026-11-29): the first v1.1 final-protocol runs trained normally, logged
their test access and then failed because the CIFAR-10 test file was not provisioned
(`Dataset not found`). No test image was read. This script evaluates the saved
best checkpoint once, with the exact model, loss and dataset config stored in the run's
`resolved_config.json`, writes `test_metrics.json` like train_fixed.py does and marks the
run completed so the queue does not retrain it.

Refuses to run unless: training finished (history.json, metrics.json, cost.json and
best_checkpoint.pt exist), no test_metrics.json exists, the run's status error is the
missing-dataset error, and the test log holds exactly one earlier entry for this run.
The new access is logged with "completes_failed_access": true.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch  # noqa: E402

from nas import data, losses, training  # noqa: E402
from nas.provenance import test_data_fingerprint  # noqa: E402
import train_fixed  # noqa: E402

MISSING = "Dataset not found or corrupted"
# 2026-12-01: Tiny-ImageNet runs trained, logged their test access and stopped at the
# test/train-validation duplicate guard before reading any test batch. The official test
# split is kept unchanged and the duplicate count is recorded with the metrics.
OVERLAP = "Identical image files occur across test and train/validation"
ALLOWED_FAILURES = (MISSING, OVERLAP)


def check(output, test_log):
    for name in ("history.json", "metrics.json", "cost.json", "best_checkpoint.pt", "resolved_config.json"):
        if not (output / name).is_file():
            raise SystemExit(f"{output.name}: training not finished ({name} missing)")
    if (output / "test_metrics.json").exists():
        raise SystemExit(f"{output.name}: test_metrics.json already exists")
    status = json.loads((output / "status.json").read_text(encoding="utf-8"))
    error = status.get("error") or ""
    if status.get("state") != "failed" or not any(kind in error for kind in ALLOWED_FAILURES):
        raise SystemExit(f"{output.name}: not a missing-dataset or test-overlap failure")
    entries = [json.loads(line) for line in test_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    mine = [e for e in entries if Path(e["output"]).resolve() == output.resolve()]
    if len(mine) != 1:
        raise SystemExit(f"{output.name}: expected one earlier test-log entry, found {len(mine)}")
    return status, mine[0]


def evaluate(output, test_log, device):
    status, earlier = check(output, test_log)
    resolved = json.loads((output / "resolved_config.json").read_text(encoding="utf-8"))
    config, spec, seed = resolved["config"], resolved["model_spec"], resolved["seed"]
    protocol_sha256 = resolved["protocol_sha256"]
    if earlier["protocol_sha256"] != protocol_sha256 or earlier["model"] != spec:
        raise SystemExit(f"{output.name}: test-log entry does not match the run")
    training.seed_everything(seed, config.get("deterministic", True))
    model = train_fixed._load_model(spec, config).to(device)
    checkpoint = torch.load(output / "best_checkpoint.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    record = {"model": spec, "seed": seed, "protocol_sha256": protocol_sha256, "output": str(output),
              "time": datetime.now(timezone.utc).isoformat(), "retest": False,
              "completes_failed_access": True, "earlier_access_time": earlier["time"]}
    with test_log.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")
        file.flush()
        os.fsync(file.fileno())
    test_loader = data.test_loader(config["dataset"], seed, allow_train_val_overlap=True)
    fingerprint = test_data_fingerprint(config["dataset"], test_loader)
    recorded = []   # logits captured during the same single test pass (for Top-5 / McNemar)
    hook = model.register_forward_hook(lambda _m, _i, out: recorded.append(out.detach().float().cpu()))
    try:
        metrics = training.run_epoch(model, test_loader, device, config["dataset"]["num_classes"],
                                     losses.make_loss(resolved["loss"], device))
    finally:
        hook.remove()
    if test_data_fingerprint(config["dataset"], test_loader) != fingerprint:
        raise AssertionError("Test data fingerprint changed during evaluation")
    train_fixed._atomic_json(output / "test_metrics.json", {
        "model_spec": spec, "seed": seed, "protocol_sha256": protocol_sha256, "test": metrics,
        "test_data_fingerprint": fingerprint, "retest": False,
        "test_train_val_overlap_images": test_loader.train_val_overlap,
        "evaluated_by": "scripts/evaluate_test_only.py", "device": str(device),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "predictions": train_fixed._save_test_predictions(output, recorded, test_loader, metrics),
    })
    history = json.loads((output / "history.json").read_text(encoding="utf-8"))
    status.update(state="completed", epoch=len(history), error=None,
                  updated_at=datetime.now(timezone.utc).isoformat(),
                  note="test evaluated by evaluate_test_only.py after a failed test step")
    train_fixed._atomic_json(output / "status.json", status)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("outputs", nargs="+", type=Path)
    parser.add_argument("--test-log", type=Path, default=ROOT / "experiments/v11/test_access_log.jsonl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    for output in args.outputs:
        output = output.resolve()
        metrics = evaluate(output, args.test_log, torch.device(args.device))
        print(f"{output.name}: test_macro_f1={metrics['macro_f1']:.4f} accuracy={metrics['accuracy']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
