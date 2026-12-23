"""Build the LEGONAS-Bench release folder (1,000 architectures) from the raw experiment outputs (read-only).

Usage (from the repository root):
    python scripts/bench/build_legonas_bench.py --out legonas_bench

Inputs (not in Git): experiments/cifar10_nas_fullscale_nsga2_seed11 (both searches),
experiments/v11 (homogeneous ablation, final protocol, transfer, test-access log),
experiments/v11_strong (stronger-recipe run), experiments/bench_grow (random search, uniform
extension, first follow-up runs) and experiments/followup_2 (second follow-up runs). Proxy
scores: scripts/bench_grow/score_proxies.py. Names of the training computers are not exported.
Confusion matrices, checkpoints and per-image predictions are not exported.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT))
from rank_stability import _is_cache_hit, _read_proposals, _resolve_run_dir  # noqa: E402
from nas.search_space import GENES, SEARCH_SPACE_VERSION, STAGE_CHOICES, STEM_CHOICES  # noqa: E402

SEARCH_DIR = ROOT / "experiments" / "cifar10_nas_fullscale_nsga2_seed11"
V11 = ROOT / "experiments" / "v11"
V11_STRONG = ROOT / "experiments" / "v11_strong"
BENCH_GROW = ROOT / "experiments" / "bench_grow"
BENCH_GROW_2 = ROOT / "experiments" / "followup_2"
PROXIES = BENCH_GROW / "proxies_1k.csv"
# Trained, but not part of the comparison (see legonas_bench/README.md).
EXCLUDED = "mobilenetv4_conv"
COMPONENTS = ("stem", "stages.0", "stages.1", "stages.2", "stages.3", "pool", "head")
COMPONENT_NAMES = ("stem", "stage1", "stage2", "stage3", "stage4", "pool", "head")
SEARCH_PARTS = ("bench_uniform", "random_search", "rs_desktop")
FOLLOWUP_PARTS = {"exp_strong", "exp_homog", "exp_native32", "exp_small", "exp_anchor"}
FOLLOWUP_2 = {"extra_seeds": "extra_seeds", "small_networks": "small_networks", "model_proposals": "model_proposals"}
SEARCH_GPU = "NVIDIA GeForce RTX 3060"


def genome_id(values):
    return "-".join(str(v) for v in values)


def build_candidates():
    _, proposals = _read_proposals([SEARCH_DIR])
    order = {}
    for row in proposals:
        order.setdefault(row["algorithm"], []).append(row)
    by_eval = {}
    for algorithm, rows in order.items():
        rows.sort(key=lambda r: r["_row_number"])
        for index, row in enumerate(rows):
            row["_proposal_index"] = index
            by_eval.setdefault(str(row["evaluation_id"]).strip(), []).append(row)

    candidates, curves = [], []
    for evaluation_id, rows in sorted(by_eval.items()):
        owner = sorted((r for r in rows if not _is_cache_hit(r["cache_hit"])),
                       key=lambda r: (r["algorithm"], r["_proposal_index"]))[0]
        run_dir = _resolve_run_dir(owner["_results_path"], owner["run_id"])
        metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        gid = genome_id(owner[g] for g in GENES)
        record = {"genome_id": gid}
        record.update({g: owner[g] for g in GENES})
        record.update({
            "algorithm": owner["algorithm"],
            "search_seed": int(owner["search_seed"]),
            "training_seed": int(owner["training_seed"]),
            "proposal_index": int(owner["_proposal_index"]),
            "random_initial_sample": int(owner["_proposal_index"]) < 8,
            "n_proposals": len(rows),
            "val_macro_f1": float(owner["macro_f1"]),
            "val_accuracy": float(owner["accuracy"]),
            "val_balanced_accuracy": float(owner["balanced_accuracy"]),
            "val_loss": float(owner["loss"]),
            "parameters": int(owner["parameters"]),
            "inference_parameters": int(owner["inference_parameters"]),
            "flops": int(owner["flops"]),
            "latency_gpu_bs16_ms": float(owner["latency_mean_ms"]),
            "latency_gpu_bs16_std_ms": float(owner["latency_std_ms"]),
            "best_epoch": int(owner["best_epoch"]),
            "total_epochs": int(owner["total_epochs"]),
            "early_stopped": bool(metrics.get("early_stopped")),
            "training_seconds": float(owner["training_duration_seconds"]),
            "peak_gpu_allocated_bytes": int(owner["peak_gpu_allocated_bytes"]),
        })
        components = metrics.get("components", {})
        for key, name in zip(COMPONENTS, COMPONENT_NAMES):
            comp = components.get(key, {})
            record[f"params_{name}"] = comp.get("parameters")
            record[f"flops_{name}"] = comp.get("flops")
        record["evaluation_id"] = evaluation_id
        candidates.append(record)

        history = pd.read_csv(run_dir / "history.csv")
        for _, h in history.iterrows():
            curves.append({
                "genome_id": gid,
                "epoch": int(h["epoch"]),
                "learning_rate": float(h["learning_rate"]),
                "train_loss": float(h["train_loss"]),
                "train_macro_f1": float(h["train_macro_f1"]),
                "val_loss": float(h["validation_loss"]),
                "val_macro_f1": float(h["validation_macro_f1"]),
            })
    return pd.DataFrame(candidates), pd.DataFrame(curves)


def build_proxies(candidates):
    proxies = pd.read_csv(PROXIES)
    # "zico" is the score of the reference implementation, the one reported in the paper.
    proxies = proxies.drop(columns="zico").rename(columns={"zico_ref": "zico", "seconds": "duration_seconds"})
    keep = ["genome_id", "init_seed", "grad_norm", "snip", "synflow", "naswot", "zico", "layers", "duration_seconds"]
    proxies = proxies[keep]
    if set(candidates["genome_id"]) != set(proxies["genome_id"]):
        raise ValueError("proxy scores and candidates do not cover the same architectures")
    return proxies


def read_v11_run(run_dir, campaign, group, default_seed=None):
    history = pd.read_csv(run_dir / "history.csv")
    cost = json.loads((run_dir / "cost.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    spec = str(metrics.get("model_spec") or cost.get("model_spec"))
    run = {
        "campaign": campaign,
        "group": group,
        "run": run_dir.name,
        "model_spec": spec,
        "seed": metrics.get("seed", default_seed),
        "protocol_sha256": metrics.get("protocol_sha256"),
        "best_epoch": metrics.get("best_epoch"),
        "epochs_run": int(history["epoch"].max()),
        "inference_parameters": cost.get("inference_parameters"),
        "flops": cost.get("flops_nas"),
    }
    extra_path = run_dir / "extra.json"
    run["gpu"] = (json.loads(extra_path.read_text(encoding="utf-8"))["sessions"][-1]["gpu"]
                  if extra_path.is_file() else SEARCH_GPU)
    for name, lat in (cost.get("latency") or {}).items():
        run[f"latency_{name}_ms"] = (lat or {}).get("milliseconds_per_batch")
    for key, value in (metrics.get("validation") or {}).items():
        if isinstance(value, (int, float)):
            run[f"val_{key}"] = value
    test_path = run_dir / "test_metrics.json"
    if test_path.is_file():
        test = json.loads(test_path.read_text(encoding="utf-8"))["test"]
        for key in ("accuracy", "balanced_accuracy", "macro_f1", "precision_macro", "recall_macro", "loss"):
            run[f"test_{key}"] = test.get(key)
    hist = history.copy()
    hist.insert(0, "run", run_dir.name)
    hist.insert(0, "group", group)
    hist.insert(0, "campaign", campaign)
    return run, hist


def build_v11():
    runs, curves = [], []
    for root in (V11, V11_STRONG):
        for group_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            if group_dir.name in {"logs", "gpu_smoke", "baselines_search"}:
                continue
            for run_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
                if EXCLUDED in run_dir.name:
                    continue
                if not (run_dir / "history.csv").is_file() or not (run_dir / "metrics.json").is_file():
                    continue
                run, hist = read_v11_run(run_dir, root.name, group_dir.name)
                runs.append(run)
                curves.append(hist)
    return pd.DataFrame(runs), pd.concat(curves, ignore_index=True)


def read_grow_candidate(job, run_dir, metrics, record, search_seed):
    part = job["part"]
    cost = json.loads((run_dir / "cost.json").read_text(encoding="utf-8"))
    history = pd.read_csv(run_dir / "history.csv")
    total_epochs = int(history["epoch"].max())
    early_stopped = metrics.get("early_stopped")
    config_path = run_dir / "resolved_config.json"
    if early_stopped is None and config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        early_stopped = total_epochs < config["config"]["training"]["epochs"]

    record.update(zip(GENES, job["genome"].split("-"), strict=True))
    record.update(
        algorithm="uniform" if part == "bench_uniform" else "random_search",
        search_seed=None if part == "bench_uniform" else search_seed,
        training_seed=metrics.get("seed", job.get("seed", 11)),
        proposal_index=job["proposal_index"],
        random_initial_sample=False,
        n_proposals=1,
        val_balanced_accuracy=metrics["validation"]["balanced_accuracy"],
        val_loss=metrics["validation"]["loss"],
        parameters=cost["training_parameters"],
        inference_parameters=cost["inference_parameters"],
        flops=cost["flops_nas"],
        best_epoch=metrics["best_epoch"],
        total_epochs=total_epochs,
        early_stopped=early_stopped,
        evaluation_id=run_dir.name,
        source=part,
    )
    components = (cost.get("nas_cost") or {}).get("components") or {}
    for key, name in zip(COMPONENTS, COMPONENT_NAMES):
        component = components.get(key, {})
        record[f"params_{name}"] = component.get("parameters")
        record[f"flops_{name}"] = component.get("flops")

    history = history.rename(columns={"lr": "learning_rate"})
    history.insert(0, "genome_id", job["genome"])
    return record, history


def add_bench_grow(candidates, curves, runs, run_curves, data):
    job_list = json.loads((BENCH_GROW / "jobs.json").read_text(encoding="utf-8"))
    search_seed = job_list.get("meta", {}).get("search_seed")
    candidates = candidates.assign(source="search", gpu=SEARCH_GPU)
    original = candidates.set_index("genome_id")["val_accuracy"]
    seen = set(original.index)
    search_runs, pairs, by_gpu, followups, followup_curves = [], [], {}, [], []
    for job in job_list["jobs"]:
        part = job["part"]
        run_dir = BENCH_GROW / "runs" / f"{part}_{job['proposal_index']:04d}"
        metrics_path = run_dir / "metrics.json"
        if not job["train"] or not metrics_path.is_file():
            continue
        if part in FOLLOWUP_PARTS:
            run, history = read_v11_run(run_dir, "followup_1", part, job.get("seed", 11))
            followups.append(run)
            followup_curves.append(history)
            continue
        if part not in SEARCH_PARTS and part != "hw_noise":
            continue
        if job.get("recipe", "search") != "search" and part != "hw_noise":
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        extra = json.loads((run_dir / "extra.json").read_text(encoding="utf-8"))
        session = extra["sessions"][-1]
        gid = job["genome"]
        record = {
            "genome_id": gid,
            "gpu": session["gpu"],
            "val_macro_f1": metrics["validation"]["macro_f1"],
            "val_accuracy": metrics["validation"]["accuracy"],
            "training_seconds": extra["training_seconds"],
        }
        if part == "hw_noise":
            pairs.append((gid, "search", original[gid], record["val_accuracy"]))
            continue
        if part in ("random_search", "rs_desktop"):
            by_gpu.setdefault(gid, {})[session["gpu"]] = record["val_accuracy"]
        record["peak_gpu_allocated_bytes"] = extra["peak_gpu_allocated_bytes"]
        priority = (session["gpu"] == SEARCH_GPU, SEARCH_PARTS.index(part))
        search_runs.append((priority, job, run_dir, metrics, record))

    new_rows, new_curves = [], [curves]
    for _, job, run_dir, metrics, record in sorted(search_runs, key=lambda item: item[0]):
        gid = record["genome_id"]
        if gid in seen:
            continue
        seen.add(gid)
        row, history = read_grow_candidate(job, run_dir, metrics, record, search_seed)
        new_rows.append(row)
        new_curves.append(history[curves.columns])

    candidates = pd.DataFrame(candidates.to_dict("records") + new_rows, columns=candidates.columns)
    candidates["search_seed"] = candidates["search_seed"].astype("Int64")
    pairs += [(gid, "random_search", v[SEARCH_GPU], next(a for g, a in v.items() if g != SEARCH_GPU))
              for gid, v in by_gpu.items() if len(v) == 2]
    pd.DataFrame(pairs, columns=["genome_id", "origin", "val_accuracy_rtx3060", "val_accuracy_rtx5060ti"]
                 ).to_csv(data / "hardware_pairs.csv", index=False)
    for run_dir in sorted((BENCH_GROW_2 / "runs").iterdir()):
        part, index = run_dir.name.rsplit("_", 1)
        run, history = read_v11_run(run_dir, "followup_2", FOLLOWUP_2[part])
        run["run"] = history["run"] = f"{FOLLOWUP_2[part]}_{index}"
        followups.append(run)
        followup_curves.append(history)
    if followups:
        runs = pd.DataFrame(runs.to_dict("records") + followups, columns=runs.columns)
        run_curves = pd.concat([run_curves, *followup_curves], ignore_index=True)

    counts = candidates["source"].value_counts().reindex(("search", *SEARCH_PARTS), fill_value=0)
    print("rows per source: " + ", ".join(f"{source}={count}" for source, count in counts.items()))
    print(f"unique_genomes={len(seen)} duplicates_dropped={len(search_runs) - len(new_rows)} "
          f"hardware_pairs={len(pairs)} followup_runs={len(followups)}")
    return candidates, pd.concat(new_curves, ignore_index=True), runs, run_curves


def sanitize_access_log(out_path):
    lines = []
    for line in (V11 / "test_access_log.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        if EXCLUDED in entry.get("model", ""):
            continue
        output = Path(entry.get("output", ""))
        parts = output.parts
        if "experiments" in parts:
            entry["output"] = "/".join(parts[parts.index("experiments"):])
        lines.append(json.dumps(entry, ensure_ascii=False))
    for root, campaign in ((BENCH_GROW, "followup_1"), (BENCH_GROW_2, "followup_2")):
        for path in sorted(root.glob("runs/*/test_access.jsonl")):
            part, index = path.parent.name.rsplit("_", 1)
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    entry["output"] = f"{campaign}/{FOLLOWUP_2.get(part, part)}_{index}"
                    lines.append(json.dumps(entry, ensure_ascii=False))
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "legonas_bench")
    args = ap.parse_args()
    data = args.out / "data"
    data.mkdir(parents=True, exist_ok=True)

    candidates, curves = build_candidates()
    if len(candidates) != 215:
        raise ValueError(f"expected 215 candidates, got {len(candidates)}")
    if int(candidates["random_initial_sample"].sum()) != 16:
        raise ValueError("expected 16 random initial samples")
    runs, run_curves = build_v11()
    candidates, curves, runs, run_curves = add_bench_grow(candidates, curves, runs, run_curves, data)
    if len(candidates) != 1000:
        raise ValueError(f"expected 1000 candidates, got {len(candidates)}")
    proxies = build_proxies(candidates)

    candidates.to_csv(data / "candidates.csv", index=False)
    curves.to_csv(data / "candidate_curves.csv", index=False)
    proxies.to_csv(data / "proxies.csv", index=False)
    runs.to_csv(data / "retrained_runs.csv", index=False)
    run_curves.to_csv(data / "retrained_curves.csv", index=False)
    n_access = sanitize_access_log(data / "test_access_log.jsonl")

    space = {
        "search_space_version": SEARCH_SPACE_VERSION,
        "genes": list(GENES),
        "stems": list(STEM_CHOICES),
        "stage_blocks": list(STAGE_CHOICES),
        "stage_widths": [32, 64, 128, 256],
        "blocks_per_stage": 1,
        "input_resolution": [224, 224],
        "n_architectures": len(STEM_CHOICES) * len(STAGE_CHOICES) ** 4,
        "genome_id_format": "stem-stage1-stage2-stage3-stage4",
    }
    (args.out / "search_space.json").write_text(json.dumps(space, indent=2) + "\n", encoding="utf-8")

    protocols = args.out / "protocols"
    protocols.mkdir(exist_ok=True)
    for name in ("final_protocol.yaml", "final_protocol_tinyimagenet.yaml", "final_protocol_sbn_tiny.yaml",
                 "final_protocol_strong.yaml",
                 "search_protocol_override.yaml", "cifar100_base.yaml", "tinyimagenet_base.yaml",
                 "finalists.json"):
        shutil.copy2(ROOT / "configs" / "v11" / name, protocols / name)
    shutil.copy2(ROOT / "configs" / "bench_grow" / "final_protocol_native32.yaml", protocols)

    # Normalize every text file to LF so the checksums hold on every OS.
    for path in args.out.rglob("*"):
        if path.is_file() and path.suffix in {".csv", ".json", ".jsonl", ".yaml", ".md", ".py", ".cff", ""}:
            raw = path.read_bytes()
            if b"\r\n" in raw:
                path.write_bytes(raw.replace(b"\r\n", b"\n"))

    sums = []
    for path in sorted(p for p in args.out.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sums.append(f"{digest}  {path.relative_to(args.out).as_posix()}")
    (args.out / "SHA256SUMS").write_bytes(("\n".join(sums) + "\n").encode("utf-8"))
    print(f"candidates={len(candidates)} curve_rows={len(curves)} retrained_runs={len(runs)} "
          f"retrained_curve_rows={len(run_curves)} test_accesses={n_access}")


if __name__ == "__main__":
    main()
