"""Minimal loader for LEGONAS-Bench (requires pandas).

Example:
    from legonas_bench import LegonasBench
    bench = LegonasBench()                      # folder containing this file
    row = bench.query("inception-unireplknet-convnextv2-mixnet-regnet")
    curve = bench.curve(row["genome_id"])        # per-epoch validation curve
    early = bench.at_epoch(5)                    # every candidate's value after 5 epochs
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

GENES = ("stem", "stage1", "stage2", "stage3", "stage4")


class LegonasBench:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root is not None else Path(__file__).resolve().parent
        data = self.root / "data"
        self.space = json.loads((self.root / "search_space.json").read_text(encoding="utf-8"))
        self.candidates = pd.read_csv(data / "candidates.csv")
        self.curves = pd.read_csv(data / "candidate_curves.csv")
        self.proxies = pd.read_csv(data / "proxies.csv")
        self.retrained = pd.read_csv(data / "retrained_runs.csv")
        self.retrained_curves = pd.read_csv(data / "retrained_curves.csv")

    @staticmethod
    def genome_id(genome) -> str:
        """Accept 'stem-s1-s2-s3-s4', a 5-sequence or a dict with the five genes."""
        if isinstance(genome, str):
            return genome
        if isinstance(genome, dict):
            return "-".join(str(genome[g]) for g in GENES)
        return "-".join(str(g) for g in genome)

    def uniform(self) -> pd.DataFrame:
        """The architectures drawn uniformly at random; use these for statements about the whole space."""
        drawn = self.candidates["algorithm"].isin(["uniform", "random_search"])
        return self.candidates[drawn | self.candidates["random_initial_sample"]].reset_index(drop=True)

    def query(self, genome) -> pd.Series:
        """Final search-protocol results, costs and metadata of one candidate."""
        gid = self.genome_id(genome)
        hit = self.candidates[self.candidates["genome_id"] == gid]
        if hit.empty:
            raise KeyError(f"{gid} is not one of the {len(self.candidates)} trained architectures")
        return hit.iloc[0]

    def curve(self, genome) -> pd.DataFrame:
        """Per-epoch learning rate, train/validation loss and Macro-F1 of one candidate."""
        gid = self.genome_id(genome)
        return self.curves[self.curves["genome_id"] == gid].reset_index(drop=True)

    def proxy_scores(self, genome=None, average_seeds: bool = True) -> pd.DataFrame:
        """Zero-cost proxy scores (3 initialization seeds per candidate)."""
        table = self.proxies
        if genome is not None:
            table = table[table["genome_id"] == self.genome_id(genome)]
        if average_seeds:
            table = table.drop(columns=["init_seed"]).groupby("genome_id", as_index=False).mean()
        return table.reset_index(drop=True)

    def at_epoch(self, k: int, metric: str = "val_macro_f1", best_so_far: bool = False) -> pd.DataFrame:
        """Each candidate's metric after k epochs (NaN if it stopped earlier) and its final value."""
        curves = self.curves.sort_values(["genome_id", "epoch"])
        if best_so_far:
            curves = curves.assign(**{metric: curves.groupby("genome_id")[metric].cummax()})
        at_k = curves[curves["epoch"] == k][["genome_id", metric]].rename(columns={metric: f"{metric}@{k}"})
        out = self.candidates[["genome_id", "val_macro_f1", "total_epochs"]].merge(at_k, on="genome_id", how="left")
        return out.rename(columns={"val_macro_f1": "final_val_macro_f1"})


if __name__ == "__main__":
    bench = LegonasBench()
    best = bench.candidates.sort_values("val_macro_f1", ascending=False).iloc[0]
    print(len(bench.candidates), "candidates; best:", best["genome_id"], round(best["val_macro_f1"], 4))
