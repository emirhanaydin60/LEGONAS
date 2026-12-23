"""Train one bench candidate under a named recipe (wrapper around scripts/train_fixed.py).

Adds what train_fixed does not record: peak GPU memory (max over resumed sessions), accumulated
training wall time, host and GPU name. Written to <output>/extra.json. Resume = same command.
Usage: python -I scripts/bench_grow/train_candidate.py --genome SPEC --output DIR [--recipe NAME] [--seed SEED]
"""
import argparse, json, os, socket, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch
import train_fixed


def atomic_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--genome", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--recipe", default="search")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    recipes = json.loads((ROOT / "configs/bench_grow/recipes.json").read_text(encoding="utf-8"))
    if a.recipe not in recipes:
        ap.error(f"unknown recipe {a.recipe!r}; choose from {', '.join(recipes)}")
    recipe = recipes[a.recipe]
    model = a.genome if ":" in a.genome else "genome:" + a.genome.replace("-", ",")
    out = a.output if a.output.is_absolute() else ROOT / a.output
    train_args = ["--base-config", recipe["base"], "--protocol-config", recipe["protocol"],
                  "--model", model, "--seed", str(a.seed), "--output", str(out), "--skip-latency"]
    if recipe["evaluate_test"]:
        train_args.extend(["--evaluate-test", "--test-log", str(out / "test_access.jsonl")])
    out.mkdir(parents=True, exist_ok=True)
    extra_path = out / "extra.json"
    extra = json.loads(extra_path.read_text(encoding="utf-8")) if extra_path.exists() else {
        "genome": a.genome, "training_seconds": 0.0, "peak_gpu_allocated_bytes": 0, "sessions": []}
    extra.update(recipe=a.recipe, seed=a.seed)
    prev = extra.pop("current_session", None)
    if prev:  # previous session was killed: keep its last heartbeat
        extra["training_seconds"] += prev["seconds"]
        extra["peak_gpu_allocated_bytes"] = max(extra["peak_gpu_allocated_bytes"], prev["peak"])
        extra["sessions"].append({**prev, "completed": False})
    host = socket.gethostname()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    t0 = time.time()
    lock, stop = threading.Lock(), threading.Event()

    def peak():
        return int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0

    def heartbeat():
        while not stop.wait(30):
            with lock:
                extra["current_session"] = {"host": host, "gpu": gpu, "seconds": time.time() - t0,
                                            "peak": peak(), "torch": torch.__version__}
                atomic_json(extra_path, extra)
    threading.Thread(target=heartbeat, daemon=True).start()
    ok = False
    try:
        train_fixed.main(train_args)
        ok = True
    finally:
        stop.set()
        with lock:
            dt = time.time() - t0
            extra.pop("current_session", None)
            extra["training_seconds"] += dt
            extra["peak_gpu_allocated_bytes"] = max(extra["peak_gpu_allocated_bytes"], peak())
            extra["sessions"].append({"host": host, "gpu": gpu, "seconds": dt, "completed": ok,
                                      "torch": torch.__version__, "ended_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            extra["trained_on"] = f"{host}/{gpu}"
            atomic_json(extra_path, extra)

if __name__ == "__main__":
    main()
