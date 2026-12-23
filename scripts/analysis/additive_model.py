"""Main benchmark results of the paper from the released LEGONAS-Bench tables only (CPU, about one minute).

    python scripts/analysis/additive_model.py --bench legonas_bench

Prints the block map of the uniform sample, the cross-validated additive model, its comparison with
position-free predictors, short training and NASWOT on the same held-out architectures, and the
agreement of the two GPU types.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

GENES = ["stem", "stage1", "stage2", "stage3", "stage4"]


def uniform_sample(candidates):
    """801 uniformly drawn architectures: random search, the uniform extension and the 16 initial samples."""
    keep = candidates.algorithm.isin(["uniform", "random_search"]) | candidates.random_initial_sample
    return candidates[keep].reset_index(drop=True)


def ridge(X, y, penalty=1.0):
    """Ridge regression with an unpenalized intercept; returns the prediction function."""
    mean, intercept = X.mean(0), y.mean()
    A = X - mean
    w = np.linalg.solve(A.T @ A + penalty * np.eye(A.shape[1]), A.T @ (y - intercept))
    return lambda Z: intercept + (Z - mean) @ w


def one_hot(table, columns):
    return pd.get_dummies(table[columns], prefix=columns).to_numpy(float)


def rho(a, b):
    return spearmanr(a, b)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bench", type=Path, default=Path(__file__).resolve().parents[2] / "legonas_bench")
    data = parser.parse_args().bench / "data"
    u = uniform_sample(pd.read_csv(data / "candidates.csv"))
    accuracy = 100 * u.val_accuracy
    print(f"uniform sample: {len(u)} architectures, validation accuracy {accuracy.mean():.2f} +- {accuracy.std():.2f}")

    print("\nmean validation accuracy (%) by block and stage")
    print(pd.DataFrame({g: accuracy.groupby(u[g]).mean() for g in GENES[1:]}).round(2).to_string())

    X, y = one_hot(u, GENES), accuracy.to_numpy()
    scores = []
    for repeat in range(20):
        prediction = np.empty(len(y))
        for fold in np.array_split(np.random.default_rng(repeat).permutation(len(y)), 5):
            train = np.setdiff1d(np.arange(len(y)), fold)
            prediction[fold] = ridge(X[train], y[train])(X[fold])
        scores.append((rho(prediction, y), 1 - ((prediction - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
    print("\nadditive model, 5-fold cross-validation: rho %.3f, R2 %.3f" % tuple(np.mean(scores, 0)))

    curves = pd.read_csv(data / "candidate_curves.csv").pivot(index="genome_id", columns="epoch", values="val_macro_f1")
    naswot = pd.read_csv(data / "proxies.csv").groupby("genome_id").naswot.mean()
    blocks = sorted(set(u.stage1))
    counts = np.stack([(u[GENES[1:]] == b).sum(axis=1) for b in blocks], axis=1).astype(float)
    fitted = {"additive model": X, "stem and block counts (no position)": np.hstack([one_hot(u, ["stem"]), counts]),
              "block of stage 4 only": one_hot(u, ["stage4"])}
    direct = {"8 epochs of training": curves.loc[u.genome_id, 8].to_numpy(),
              "5 epochs of training": curves.loc[u.genome_id, 5].to_numpy(), "NASWOT": naswot.loc[u.genome_id].to_numpy()}
    target, small = 100 * u.val_macro_f1.to_numpy(), (u.inference_parameters <= 400_000).to_numpy()
    rows = {}
    for repeat in range(100):
        order = np.random.default_rng(1000 + repeat).permutation(len(u))
        fit, test = order[:200], order[200:]
        signals = {name: ridge(Z[fit], target[fit])(Z[test]) for name, Z in fitted.items()}
        signals.update({name: v[test] for name, v in direct.items()})
        for name, v in signals.items():
            rows.setdefault(name, []).append((rho(v, target[test]), rho(v[small[test]], target[test][small[test]])))
    print("\nrank correlation with the final validation Macro-F1 on 601 held-out architectures (fit on 200, 100 splits)")
    print(pd.DataFrame({k: np.mean(v, 0) for k, v in rows.items()}, index=["all", "<= 400k parameters"]).T.round(3).to_string())

    pairs = pd.read_csv(data / "hardware_pairs.csv")
    difference = 100 * (pairs.val_accuracy_rtx5060ti - pairs.val_accuracy_rtx3060)
    print("\n%d architectures trained on both GPU types: mean difference %.2f points, rank correlation %.3f" % (
        len(pairs), difference.mean(), rho(pairs.val_accuracy_rtx3060, pairs.val_accuracy_rtx5060ti)))


if __name__ == "__main__":
    main()
