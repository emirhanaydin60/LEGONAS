"""Within-family analysis of zero-cost proxies (CPU only, reads existing CSVs).

Question: do the proxies fail globally only because blocks from different families
produce scores on different scales? If so, they should rank candidates well *inside*
a group that shares the same block at one position.

Inputs:  proxies.csv (one row per candidate x init seed) and the candidate CSV with the
         final validation Macro-F1. Extra proxy CSVs (e.g. a re-computed ZiCo) can be
         merged with --extra name=path:column.
Outputs: within_family.csv (one row per position/block/proxy), within_family_summary.csv
         (pooled per proxy), family_variance.csv (share of proxy variance explained by
         the block label at each position), README section printed to stdout.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

POSITIONS = ("stem", "stage1", "stage2", "stage3", "stage4")
PROXIES = ("grad_norm", "snip", "synflow", "naswot", "zico")
REFERENCES = ("parameters", "flops")


def load(proxies_csv, candidates_csv, extras):
    proxies = pd.read_csv(proxies_csv)
    means = proxies.groupby("evaluation_id")[list(PROXIES)].mean()
    candidates = pd.read_csv(candidates_csv).drop_duplicates(list(POSITIONS))
    frame = candidates.set_index("evaluation_id")[list(POSITIONS) + ["macro_f1", *REFERENCES]]
    frame = frame.join(means, how="inner")
    measures = list(PROXIES) + list(REFERENCES)
    for spec in extras:
        name, rest = spec.split("=", 1)
        path, column = rest.rsplit(":", 1)
        extra = pd.read_csv(path).groupby("evaluation_id")[column].mean().rename(name)
        frame = frame.join(extra, how="left")
        measures.append(name)
    return frame, measures


def fisher_pool(rhos, sizes):
    """n-3 weighted Fisher-z mean of correlations."""
    z = [math.atanh(max(min(r, 0.999999), -0.999999)) for r in rhos]
    w = [n - 3 for n in sizes]
    return math.tanh(sum(a * b for a, b in zip(z, w)) / sum(w))


def within_family(frame, measures, min_size):
    rows = []
    for position in POSITIONS:
        for block, group in frame.groupby(position):
            if len(group) < min_size:
                continue
            for measure in measures:
                values = group[[measure, "macro_f1"]].dropna()
                rho, p = spearmanr(values[measure], values["macro_f1"])
                rows.append({"position": position, "block": block, "n": len(values),
                             "measure": measure, "spearman": rho, "p": p})
    return pd.DataFrame(rows)


def summarize(table, measures, frame):
    rows = []
    for measure in measures:
        part = table[table.measure == measure].dropna(subset=["spearman"])
        values = frame[[measure, "macro_f1"]].dropna()
        rows.append({
            "measure": measure,
            "global_spearman": spearmanr(values[measure], values["macro_f1"])[0],
            "groups": len(part),
            "pooled_within_spearman": fisher_pool(part.spearman, part.n) if len(part) else np.nan,
            "median_within_spearman": part.spearman.median(),
            "groups_rho_ge_0.5": int((part.spearman >= 0.5).sum()),
            "groups_p_lt_0.05_positive": int(((part.p < 0.05) & (part.spearman > 0)).sum()),
        })
    return pd.DataFrame(rows)


def family_variance(frame, measures):
    """Eta squared of rank-transformed measure explained by the block label per position."""
    rows = []
    for measure in measures + ["macro_f1"]:
        ranks = frame[measure].rank()
        total = ((ranks - ranks.mean()) ** 2).sum()
        row = {"measure": measure}
        for position in POSITIONS:
            between = frame.assign(r=ranks).groupby(position)["r"].agg(["mean", "size"])
            row[position] = float((between["size"] * (between["mean"] - ranks.mean()) ** 2).sum() / total)
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--proxies", default="docs/reports/v1_p1_zero_cost/proxies.csv")
    parser.add_argument("--candidates", default="docs/reports/v1_cifar10_seed11/candidates_unique.csv")
    parser.add_argument("--output", default="docs/reports/v1_p1_zero_cost/within_family")
    parser.add_argument("--min-size", type=int, default=15)
    parser.add_argument("--extra", action="append", default=[], help="name=path:column")
    args = parser.parse_args(argv)
    frame, measures = load(args.proxies, args.candidates, args.extra)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    table = within_family(frame, measures, args.min_size)
    summary = summarize(table, measures, frame)
    variance = family_variance(frame, measures)
    table.to_csv(out / "within_family.csv", index=False)
    summary.to_csv(out / "within_family_summary.csv", index=False)
    variance.to_csv(out / "family_variance.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"candidates: {len(frame)}, groups with n>={args.min_size}: "
          f"{table[['position', 'block']].drop_duplicates().shape[0]}")
    print(summary.round(3).to_string(index=False))
    print(variance.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
