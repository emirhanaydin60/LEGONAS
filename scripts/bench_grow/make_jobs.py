"""Build the job list for the random-search baseline and the LEGONAS-Bench extension.

Part A: the 128 proposals of uniform random search, seed 11 (configs/v11/cifar10_random_seed11.yaml),
generated with scripts/random_search_strategy.py itself. Its offspring do not depend on evaluation
results, so a dummy evaluator reproduces the exact proposal order of a real run.
Part B: extra uniform samples (separate seed) until the bench reaches --target unique genomes,
excluding every genome already in the bench or in Part A.
Output: experiments/bench_grow/jobs.json (ordered; Part A first).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from nas.search_space import CHOICES, Genome
import random_search_strategy as rs

GENES = ("stem", "stage1", "stage2", "stage3", "stage4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v11/cifar10_random_seed11.yaml")
    ap.add_argument("--bench", default="legonas_bench/data/candidates.csv")
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--extra-seed", type=int, default=2026)
    ap.add_argument("--out", default="experiments/bench_grow/jobs.json")
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / a.config).read_text(encoding="utf-8"))
    choices = tuple(tuple(cfg["search_space"][g]) for g in GENES)
    assert choices == tuple(tuple(c) for c in CHOICES), "config choice order differs from CHOICES"
    s = cfg["search"]
    proposals = []
    def dummy(genome):
        proposals.append(genome)
        return {"macro_f1": 0.5, "loss": 1.0, "parameters": 1e5, "flops": 1e8}
    hist = rs.uniform_random_search(dummy, population=s["population"], iterations=s["iterations"],
                                    seed=s["seed"], choices=choices, budget=s["budget"],
                                    initial_population=s["initial_population"],
                                    duplicate_policy=s["duplicate_policy"])
    order = [h.genome for h in hist]
    assert len(order) == s["budget"]
    bench = pd.read_csv(ROOT / a.bench)
    if "source" in bench:   # the released table also holds the extension itself; start from the searches
        bench = bench[bench.source == "search"]
    known = {Genome(*r) for r in bench[list(GENES)].itertuples(index=False)}
    nsga_init = bench[(bench.algorithm == "nsga2") & bench.random_initial_sample].sort_values("proposal_index")
    nsga_init = [Genome(*r) for r in nsga_init[list(GENES)].itertuples(index=False)]
    jobs, queued = [], set()
    for i, g in enumerate(order):
        key = "-".join(g.values())
        jobs.append({"part": "random_search", "proposal_index": i, "genome": key,
                     "in_bench": g in known, "train": g not in known and g not in queued})
        queued.add(g)
    rng = np.random.default_rng(a.extra_seed)
    have = known | queued
    n_extra = a.target - len(have)
    extra = 0
    while extra < n_extra:
        g = Genome(*(opts[int(rng.integers(len(opts)))] for opts in choices))
        if g in have:
            continue
        have.add(g); extra += 1
        jobs.append({"part": "bench_uniform", "proposal_index": extra - 1, "genome": "-".join(g.values()),
                     "in_bench": False, "train": True})
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"config": a.config, "search_seed": s["seed"], "budget": s["budget"], "extra_seed": a.extra_seed,
            "target": a.target, "first8_equal_nsga2_initial": order[:8] == nsga_init,
            "rs_in_bench": sum(j["in_bench"] for j in jobs if j["part"] == "random_search"),
            "rs_internal_duplicates": s["budget"] - len(queued),
            "to_train": sum(j["train"] for j in jobs)}
    out.write_text(json.dumps({"meta": meta, "jobs": jobs}, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
