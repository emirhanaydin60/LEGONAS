"""Re-create the per-image test predictions of a run whose test evaluation did not store them.

Use case (2026-12-08): the Tiny-ImageNet R1 run (seed 11) was evaluated once with an earlier
version of evaluate_test_only.py that wrote test_metrics.json but no test_predictions.npz,
so paired tests (McNemar, paired bootstrap) were impossible for it. This script evaluates
the same best checkpoint again with the run's resolved config, logs the access as a retest
with purpose "prediction_export", and stores test_predictions.npz.

It never changes test_metrics.json, the checkpoint or any selection. It refuses to run if
predictions already exist, and the export only counts as valid if the rebuilt confusion
matrix is identical to the one stored by the original single evaluation.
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


def export(output, test_log, device):
    stored = json.loads((output / "test_metrics.json").read_text(encoding="utf-8"))
    if (output / "test_predictions.npz").exists() or stored.get("predictions", {}).get("saved"):
        raise SystemExit(f"{output.name}: predictions already stored")
    resolved = json.loads((output / "resolved_config.json").read_text(encoding="utf-8"))
    config, spec, seed = resolved["config"], resolved["model_spec"], resolved["seed"]
    if stored["model_spec"] != spec or stored["protocol_sha256"] != resolved["protocol_sha256"]:
        raise SystemExit(f"{output.name}: test_metrics.json does not match the run")
    training.seed_everything(seed, config.get("deterministic", True))
    model = train_fixed._load_model(spec, config).to(device)
    checkpoint = torch.load(output / "best_checkpoint.pt", map_location=device, weights_only=True)
    if checkpoint.get("epoch") != stored.get("checkpoint_epoch"):
        raise SystemExit(f"{output.name}: checkpoint epoch differs from the evaluated one")
    model.load_state_dict(checkpoint["model"])
    record = {"model": spec, "seed": seed, "protocol_sha256": resolved["protocol_sha256"],
              "output": str(output), "time": datetime.now(timezone.utc).isoformat(),
              "retest": True, "purpose": "prediction_export",
              "note": "same checkpoint re-evaluated only to store per-image predictions; "
                      "test_metrics.json unchanged"}
    with test_log.open("a", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(record, sort_keys=True) + "\n")
        file.flush()
        os.fsync(file.fileno())
    test_loader = data.test_loader(config["dataset"], seed, allow_train_val_overlap=True)
    fingerprint = test_data_fingerprint(config["dataset"], test_loader)
    if fingerprint != stored["test_data_fingerprint"]:
        raise SystemExit(f"{output.name}: test data fingerprint differs from the original evaluation")
    recorded = []
    hook = model.register_forward_hook(lambda _m, _i, out: recorded.append(out.detach().float().cpu()))
    try:
        metrics = training.run_epoch(model, test_loader, device, config["dataset"]["num_classes"],
                                     losses.make_loss(resolved["loss"], device))
    finally:
        hook.remove()
    reference = dict(metrics, confusion_matrix=stored["test"]["confusion_matrix"])
    info = train_fixed._save_test_predictions(output, recorded, test_loader, reference)
    summary = {"time": record["time"], "checkpoint_epoch": checkpoint.get("epoch"),
               "device": str(device), "predictions": info,
               "rerun_accuracy": metrics["accuracy"], "stored_accuracy": stored["test"]["accuracy"],
               "rerun_confusion_equals_stored": metrics["confusion_matrix"] == stored["test"]["confusion_matrix"]}
    train_fixed._atomic_json(output / "test_predictions_export.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("--test-log", type=Path, default=ROOT / "experiments/v11/test_access_log.jsonl")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    summary = export(args.output.resolve(), args.test_log, torch.device(args.device))
    print(json.dumps(summary, indent=1))
    ok = summary["rerun_confusion_equals_stored"] and summary["predictions"].get("matches_confusion_matrix")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
