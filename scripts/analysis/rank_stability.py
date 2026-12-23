"""Read-only rank stability analysis for completed NAS experiments."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


SIGNALS = (
    "validation_macro_f1",
    "best_so_far_validation_macro_f1",
    "negative_validation_loss",
)
ALGORITHMS = ("nsga2", "evolution")
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 0
MIN_EXPECTED_EPOCHS = 15
MAX_PLOT_EPOCHS = 30


def _is_cache_hit(value):
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes"}


def _number(value, description):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{description} must be numeric, got {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{description} must be finite, got {value!r}")
    return result


def _epoch_count(value, description):
    number = _number(value, description)
    if number < 1 or not number.is_integer():
        raise ValueError(f"{description} must be a positive integer, got {value!r}")
    return int(number)


def _resolve_run_dir(results_path, run_id):
    run_name = str(run_id).strip()
    if not run_name or run_name.lower() == "nan":
        raise ValueError(f"{results_path}: missing run_id")
    direct = results_path.parent / run_name
    prefixed = results_path.parent / f"run_{run_name}"
    if direct.is_dir():
        return direct
    if prefixed.is_dir():
        return prefixed
    raise FileNotFoundError(
        f"{results_path}: no run directory for run_id={run_name!r}; "
        f"checked {direct} and {prefixed}"
    )


def _read_proposals(experiment_dirs):
    results_paths = set()
    for experiment_dir in experiment_dirs:
        path = Path(experiment_dir).expanduser().resolve()
        if not path.is_dir():
            raise NotADirectoryError(f"Experiment directory does not exist: {path}")
        results_paths.update(p.resolve() for p in path.rglob("results.csv") if p.is_file())
    if not results_paths:
        raise FileNotFoundError("No results.csv files found under the supplied experiment directories")

    proposals = []
    for results_path in sorted(results_paths, key=str):
        frame = pd.read_csv(results_path)
        required = {
            "run_id", "algorithm", "evaluation_id", "macro_f1", "total_epochs",
            "training_duration_seconds", "cache_hit",
        }
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{results_path}: missing required columns: {', '.join(missing)}")
        for row_number, row in enumerate(frame.to_dict(orient="records"), start=2):
            evaluation_id = str(row.get("evaluation_id", "")).strip()
            if not evaluation_id or evaluation_id.lower() == "nan":
                raise ValueError(f"{results_path}:{row_number}: missing evaluation_id")
            row["_results_path"] = results_path
            row["_row_number"] = row_number
            proposals.append(row)
    return sorted(results_paths, key=str), proposals


def _load_candidate(evaluation_id, training_row, duplicate_count):
    results_path = training_row["_results_path"]
    run_dir = _resolve_run_dir(results_path, training_row["run_id"])
    history_path = run_dir / "history.csv"
    metrics_path = run_dir / "metrics.json"
    if not history_path.is_file():
        raise FileNotFoundError(f"{evaluation_id}: missing training history {history_path}")
    if not metrics_path.is_file():
        raise FileNotFoundError(f"{evaluation_id}: missing final metrics {metrics_path}")

    history = pd.read_csv(history_path)
    required_history = {"epoch", "validation_macro_f1", "validation_loss"}
    missing = sorted(required_history.difference(history.columns))
    if missing:
        raise ValueError(f"{history_path}: missing required columns: {', '.join(missing)}")
    if history.empty:
        raise ValueError(f"{history_path}: history has no epochs")
    history = history.sort_values("epoch", kind="mergesort").reset_index(drop=True)
    history_epochs = [
        _epoch_count(value, f"{history_path}: epoch")
        for value in history["epoch"].tolist()
    ]
    if history_epochs != list(range(1, len(history_epochs) + 1)):
        raise ValueError(f"{history_path}: epoch values must be consecutive and start at 1")
    epochs = len(history)
    declared_epochs = _epoch_count(
        training_row["total_epochs"], f"{results_path}: total_epochs for {evaluation_id}"
    )
    if epochs != declared_epochs:
        raise ValueError(
            f"{evaluation_id}: epoch count mismatch: history has {epochs} rows, "
            f"results.csv declares total_epochs={declared_epochs} ({history_path})"
        )

    final_f1 = _number(
        training_row["macro_f1"], f"{results_path}: macro_f1 for {evaluation_id}"
    )
    with metrics_path.open("r", encoding="utf-8") as file:
        metrics = json.load(file)
    if not isinstance(metrics, dict) or "macro_f1" not in metrics:
        raise ValueError(f"{metrics_path}: expected final best-checkpoint macro_f1")
    metrics_f1 = _number(metrics["macro_f1"], f"{metrics_path}: macro_f1")
    if not math.isclose(final_f1, metrics_f1, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(
            f"{evaluation_id}: results.csv macro_f1={final_f1} disagrees with "
            f"metrics.json macro_f1={metrics_f1} ({metrics_path})"
        )
    if "total_epochs" in metrics:
        metrics_epochs = _epoch_count(metrics["total_epochs"], f"{metrics_path}: total_epochs")
        if metrics_epochs != epochs:
            raise ValueError(
                f"{evaluation_id}: epoch count mismatch: history has {epochs} rows, "
                f"metrics.json declares total_epochs={metrics_epochs} ({metrics_path})"
            )

    validation_f1 = np.asarray(
        [_number(v, f"{history_path}: validation_macro_f1") for v in history["validation_macro_f1"]],
        dtype=float,
    )
    validation_loss = np.asarray(
        [_number(v, f"{history_path}: validation_loss") for v in history["validation_loss"]],
        dtype=float,
    )
    duration = _number(
        training_row["training_duration_seconds"],
        f"{results_path}: training_duration_seconds for {evaluation_id}",
    )
    if duration < 0:
        raise ValueError(f"{evaluation_id}: training_duration_seconds cannot be negative")

    algorithm = str(training_row["algorithm"]).strip().lower()
    if algorithm not in ALGORITHMS:
        raise ValueError(f"{evaluation_id}: unsupported algorithm {algorithm!r}")
    return {
        "evaluation_id": evaluation_id,
        "algorithm": algorithm,
        "final_f1": final_f1,
        "epochs": epochs,
        "duration_seconds": duration,
        "per_epoch_seconds": duration / epochs,
        "history_f1": validation_f1,
        "history_loss": validation_loss,
        "results_path": str(results_path),
        "history_path": str(history_path),
        "metrics_path": str(metrics_path),
        "proposal_count": duplicate_count,
    }


def _load_candidates(experiment_dirs):
    results_paths, proposals = _read_proposals(experiment_dirs)
    by_evaluation = {}
    for row in proposals:
        by_evaluation.setdefault(str(row["evaluation_id"]).strip(), []).append(row)

    candidates = []
    hit_rows_resolved = 0
    duplicate_training_rows = []
    for evaluation_id in sorted(by_evaluation):
        rows = by_evaluation[evaluation_id]
        training_rows = [row for row in rows if not _is_cache_hit(row["cache_hit"])]
        if not training_rows:
            raise ValueError(
                f"{evaluation_id}: cache-hit proposals have no cache_hit=False "
                "training row to resolve their history"
            )
        training_rows.sort(
            key=lambda row: (str(row["_results_path"]), row["_row_number"])
        )
        owner = training_rows[0]
        if len(training_rows) > 1:
            duplicate_training_rows.append(
                f"{evaluation_id} has {len(training_rows)} cache_hit=False rows; "
                f"using {owner['_results_path']} row {owner['_row_number']}"
            )
        owner_f1 = _number(owner["macro_f1"], f"{evaluation_id}: macro_f1")
        for row in rows:
            row_f1 = _number(row["macro_f1"], f"{evaluation_id}: duplicate macro_f1")
            if not math.isclose(owner_f1, row_f1, rel_tol=1e-6, abs_tol=1e-8):
                raise ValueError(
                    f"{evaluation_id}: duplicate proposal macro_f1 values disagree "
                    f"({owner_f1} vs {row_f1})"
                )
            if _is_cache_hit(row["cache_hit"]):
                hit_rows_resolved += 1
        candidates.append(_load_candidate(evaluation_id, owner, len(rows)))

    input_files = set(str(path) for path in results_paths)
    for candidate in candidates:
        input_files.add(candidate["history_path"])
        input_files.add(candidate["metrics_path"])
    warnings = list(duplicate_training_rows)
    if hit_rows_resolved:
        warnings.append(
            f"Resolved {hit_rows_resolved} cache-hit proposal row(s) to their "
            "cache_hit=False evaluation row for training history."
        )
    short_candidates = [c["evaluation_id"] for c in candidates if c["epochs"] < MIN_EXPECTED_EPOCHS]
    if short_candidates:
        warnings.append(
            f"{len(short_candidates)} candidate(s) trained for fewer than "
            f"{MIN_EXPECTED_EPOCHS} epochs."
        )
    return candidates, sorted(input_files), warnings, hit_rows_resolved, len(proposals)


def _signal_value(candidate, signal, epoch_index):
    if signal == "validation_macro_f1":
        return float(candidate["history_f1"][epoch_index])
    if signal == "best_so_far_validation_macro_f1":
        return float(np.max(candidate["history_f1"][: epoch_index + 1]))
    if signal == "negative_validation_loss":
        return -float(candidate["history_loss"][epoch_index])
    raise ValueError(f"Unknown signal: {signal}")


def _spearman(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return math.nan
    return float(stats.spearmanr(x, y).statistic)


def _correlation_ci(x, y, rng):
    if len(x) < 2:
        return None, None
    samples = rng.integers(
        0, len(x), size=(BOOTSTRAP_REPLICATES, len(x))
    )
    ranks_x = stats.rankdata(x[samples], axis=1)
    ranks_y = stats.rankdata(y[samples], axis=1)
    centered_x = ranks_x - ranks_x.mean(axis=1, keepdims=True)
    centered_y = ranks_y - ranks_y.mean(axis=1, keepdims=True)
    numerator = np.sum(centered_x * centered_y, axis=1)
    denominator = np.sqrt(
        np.sum(centered_x ** 2, axis=1) * np.sum(centered_y ** 2, axis=1)
    )
    estimates = np.divide(
        numerator, denominator,
        out=np.full(BOOTSTRAP_REPLICATES, np.nan),
        where=denominator > 0,
    )
    estimates = estimates[np.isfinite(estimates)]
    if not len(estimates):
        return None, None
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def _ranked_ids(candidates, values):
    return [
        candidate["evaluation_id"]
        for candidate, _ in sorted(
            zip(candidates, values),
            key=lambda pair: (-float(pair[1]), pair[0]["evaluation_id"]),
        )
    ]


def _metric_row(group_name, candidates, all_group_candidates, k, subset_flag, signal, rng):
    epoch_index = k - 1
    signal_values = np.asarray(
        [_signal_value(candidate, signal, epoch_index) for candidate in candidates],
        dtype=float,
    )
    finals = np.asarray([candidate["final_f1"] for candidate in candidates], dtype=float)
    n = len(candidates)
    rho = _spearman(signal_values, finals)
    if n >= 2 and np.ptp(signal_values) != 0 and np.ptp(finals) != 0:
        tau = float(stats.kendalltau(signal_values, finals).statistic)
    else:
        tau = math.nan
    ci_low, ci_high = _correlation_ci(signal_values, finals, rng)

    signal_order = _ranked_ids(candidates, signal_values)
    final_order = _ranked_ids(candidates, finals)
    top10_size = min(10, n)
    top10_overlap = (
        len(set(signal_order[:top10_size]).intersection(final_order[:top10_size]))
        if n else None
    )
    top10pct_size = int(math.ceil(n * 0.10)) if n else 0
    top10pct_overlap = (
        len(set(signal_order[:top10pct_size]).intersection(final_order[:top10pct_size]))
        / top10pct_size
        if top10pct_size else None
    )
    by_id = {candidate["evaluation_id"]: candidate for candidate in candidates}
    chosen_f1 = by_id[signal_order[0]]["final_f1"] if n else None
    # Regret uses the requested signed difference: selected final F1 minus global best.
    best_f1 = max((candidate["final_f1"] for candidate in all_group_candidates), default=None)
    regret = chosen_f1 - best_f1 if n and best_f1 is not None else None

    numerator_seconds = sum(
        min(k, candidate["epochs"]) * candidate["per_epoch_seconds"]
        for candidate in candidates
    )
    denominator_seconds = sum(
        candidate["epochs"] * candidate["per_epoch_seconds"]
        for candidate in candidates
    )
    budget_fraction = numerator_seconds / denominator_seconds if denominator_seconds else None
    return {
        "algorithm_group": group_name,
        "k": k,
        "signal": signal,
        "n_candidates": n,
        "subset_flag": bool(subset_flag),
        "rho": rho,
        "rho_ci_low": ci_low,
        "rho_ci_high": ci_high,
        "kendall_tau": tau,
        "top10_overlap": top10_overlap,
        "top10pct_overlap": top10pct_overlap,
        "top10pct_size": top10pct_size,
        "regret": regret,
        "budget_fraction": budget_fraction,
        "budget_gpu_hours": numerator_seconds / 3600.0,
    }


CSV_COLUMNS = [
    "algorithm_group", "k", "signal", "n_candidates", "subset_flag", "rho",
    "rho_ci_low", "rho_ci_high", "kendall_tau", "top10_overlap",
    "top10pct_overlap", "top10pct_size", "regret", "budget_fraction",
    "budget_gpu_hours",
]


def _json_value(value):
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    return value


def _summary(candidates, rows, input_files, warnings, hit_rows_resolved, proposal_count, k_min):
    groups = {}
    for group_name in ("pooled",) + ALGORITHMS:
        group_candidates = (
            candidates if group_name == "pooled"
            else [c for c in candidates if c["algorithm"] == group_name]
        )
        group_rows = [row for row in rows if row["algorithm_group"] == group_name]
        rho_by_signal = {}
        thresholds = {}
        regret_zero = {}
        for signal in SIGNALS:
            signal_rows = sorted(
                (r for r in group_rows if r["signal"] == signal), key=lambda r: r["k"]
            )
            rho_by_signal[signal] = [
                {
                    "k": r["k"],
                    "rho": _json_value(r["rho"]),
                    "rho_ci_low": _json_value(r["rho_ci_low"]),
                    "rho_ci_high": _json_value(r["rho_ci_high"]),
                }
                for r in signal_rows
            ]
            thresholds[signal] = {}
            for threshold in (0.8, 0.9):
                thresholds[signal][f"rho_ge_{threshold:.1f}"] = next(
                    (r["k"] for r in signal_rows
                     if math.isfinite(r["rho"]) and r["rho"] >= threshold),
                    None,
                )
                thresholds[signal][f"ci_low_ge_{threshold:.1f}"] = next(
                    (r["k"] for r in signal_rows
                     if r["rho_ci_low"] is not None and r["rho_ci_low"] >= threshold),
                    None,
                )
            regret_zero[signal] = next(
                (r["k"] for r in signal_rows
                 if r["regret"] is not None and abs(r["regret"]) <= 1e-12),
                None,
            )
        budgets = {}
        for budget_k in (5, 10, 15):
            matching = next(
                (r for r in group_rows if r["k"] == budget_k and r["signal"] == SIGNALS[0]),
                None,
            )
            budgets[str(budget_k)] = (
                {
                    "budget_fraction": _json_value(matching["budget_fraction"]),
                    "budget_gpu_hours": _json_value(matching["budget_gpu_hours"]),
                    "n_candidates": matching["n_candidates"],
                    "subset_flag": matching["subset_flag"],
                }
                if matching else None
            )
        group_input_files = {
            path for path in input_files if Path(path).name == "results.csv"
        }
        for candidate in group_candidates:
            group_input_files.add(candidate["history_path"])
            group_input_files.add(candidate["metrics_path"])
        groups[group_name] = {
            "K": k_min,
            "n_candidates": len(group_candidates),
            "input_files": sorted(group_input_files),
            "warnings": warnings,
            "rho_by_k": rho_by_signal,
            "smallest_k_rho_thresholds": thresholds,
            "smallest_k_regret_zero": regret_zero,
            "budget": budgets,
            "subset_candidate_counts": [
                {"k": r["k"], "n_candidates": r["n_candidates"]}
                for r in group_rows
                if r["signal"] == SIGNALS[0] and r["subset_flag"]
            ],
        }
    return {
        "K": k_min,
        "max_analyzed_k": max((row["k"] for row in rows), default=0),
        "bootstrap": {
            "method": "candidate-level percentile bootstrap",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "confidence_level": 0.95,
        },
        "signals": list(SIGNALS),
        "candidate_counts": {
            "pooled": len(candidates),
            **{algorithm: sum(c["algorithm"] == algorithm for c in candidates)
               for algorithm in ALGORITHMS},
        },
        "proposal_count": proposal_count,
        "cache_hit_rows_resolved": hit_rows_resolved,
        "input_files": input_files,
        "warnings": warnings,
        "groups": groups,
    }


def _plot_rho(rows, k_min, output_path):
    colors = ("tab:blue", "tab:orange", "tab:green")
    fig, axis = plt.subplots(figsize=(9, 5.5))
    pooled_rows = [r for r in rows if r["algorithm_group"] == "pooled"]
    for signal, color in zip(SIGNALS, colors):
        signal_rows = sorted(
            (r for r in pooled_rows if r["signal"] == signal), key=lambda r: r["k"]
        )
        for subset, linestyle, suffix in (
            (False, "-", ""),
            (True, "--", " (subset)"),
        ):
            selected = [r for r in signal_rows if r["subset_flag"] is subset]
            if not selected:
                continue
            x = np.asarray([r["k"] for r in selected])
            y = np.asarray([r["rho"] for r in selected], dtype=float)
            low = np.asarray([
                np.nan if r["rho_ci_low"] is None else r["rho_ci_low"] for r in selected
            ], dtype=float)
            high = np.asarray([
                np.nan if r["rho_ci_high"] is None else r["rho_ci_high"] for r in selected
            ], dtype=float)
            label = signal + suffix
            axis.plot(x, y, marker="o", linewidth=1.5, linestyle=linestyle,
                      color=color, label=label)
            axis.fill_between(x, low, high, color=color, alpha=0.15)
    if k_min > 0:
        axis.axvline(k_min + 0.5, color="gray", linewidth=1, linestyle=":")
    axis.set(xlabel="Epoch k", ylabel="Spearman rho", ylim=(-1.05, 1.05),
             title="Pooled rank stability (95% bootstrap CI)")
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small", ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _plot_regret(rows, k_min, output_path):
    colors = ("tab:blue", "tab:orange", "tab:green")
    fig, axis = plt.subplots(figsize=(9, 5.5))
    pooled_rows = [r for r in rows if r["algorithm_group"] == "pooled"]
    for signal, color in zip(SIGNALS, colors):
        signal_rows = sorted(
            (r for r in pooled_rows if r["signal"] == signal), key=lambda r: r["k"]
        )
        for subset, linestyle, suffix in (
            (False, "-", ""),
            (True, "--", " (subset)"),
        ):
            selected = [r for r in signal_rows if r["subset_flag"] is subset]
            if not selected:
                continue
            axis.plot(
                [r["k"] for r in selected],
                [np.nan if r["regret"] is None else r["regret"] for r in selected],
                marker="o", linewidth=1.5, linestyle=linestyle, color=color,
                label=signal + suffix,
            )
    axis.axhline(0, color="gray", linewidth=1)
    if k_min > 0:
        axis.axvline(k_min + 0.5, color="gray", linewidth=1, linestyle=":")
    axis.set(xlabel="Epoch k", ylabel="Selected final F1 - global best final F1",
             title="Pooled final-F1 regret")
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small", ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def _write_readme(summary, output_path):
    pooled = summary["groups"]["pooled"]
    lines = [
        "# Rank stability (P1)",
        "",
        f"- Benzersiz aday: {summary['candidate_counts']['pooled']} "
        f"(NSGA-II: {summary['candidate_counts']['nsga2']}, "
        f"Evolution: {summary['candidate_counts']['evolution']}); "
        f"ortak tam-örneklem sınırı K={summary['K']}.",
        "- Cache-hit satırları `evaluation_id` ile birleştirildi; eğitim geçmişi "
        "`cache_hit=False` satırının run klasöründen okundu.",
        "- Sinyaller: k. epoch validation Macro-F1, o ana kadarki en iyi validation "
        "Macro-F1 ve negatif validation loss. Hedef, `results.csv` final validation Macro-F1.",
        "- İlişki Spearman rho ve Kendall tau ile; top-10 / top-%10 örtüşmesi ve seçilen "
        "adayın final F1'ı eksi grubun en iyi final F1'ı raporlandı.",
        f"- rho için aday düzeyinde {BOOTSTRAP_REPLICATES} tekrarlı percentile bootstrap "
        f"(Efron), seed={BOOTSTRAP_SEED}, %95 CI.",
        "- GPU bütçe oranı = "
        "`sum(min(k, epochs) * per_epoch_time) / sum(epochs * per_epoch_time)`; "
        "`per_epoch_time = training_duration_seconds / total_epochs`. GPU saatleri "
        "aynı tahmini sürelerin toplamıdır.",
        "- k>K satırları yalnızca k epoch'a ulaşan adayları kullanır (`subset_flag=True`); "
        "regret referansı her grubun tüm adaylarıdır. Negatif regret, seçilen adayın final "
        "F1'ının grubun en iyisinden düşük olduğunu gösterir.",
        "",
        "## Pooled rho eşikleri",
        "",
        "| Sinyal | rho ≥ 0.8 | rho ≥ 0.9 | CI alt sınırı ≥ 0.8 | CI alt sınırı ≥ 0.9 |",
        "|---|---:|---:|---:|---:|",
    ]
    thresholds = pooled["smallest_k_rho_thresholds"]
    for signal in SIGNALS:
        values = thresholds[signal]
        lines.append(
            f"| {signal} | {values['rho_ge_0.8']} | {values['rho_ge_0.9']} | "
            f"{values['ci_low_ge_0.8']} | {values['ci_low_ge_0.9']} |"
        )
    lines += [
        "",
        "## Pooled regret ve bütçe",
        "",
        "| Sinyal | Regret=0 en küçük k |",
        "|---|---:|",
    ]
    for signal in SIGNALS:
        lines.append(
            f"| {signal} | {pooled['smallest_k_regret_zero'][signal]} |"
        )
    lines += [
        "",
        "| k | Bütçe oranı | Tahmini GPU saat | Aday sayısı |",
        "|---:|---:|---:|---:|",
    ]
    for budget_k, values in pooled["budget"].items():
        if values is None:
            lines.append(f"| {budget_k} | n/a | n/a | n/a |")
        else:
            fraction = values["budget_fraction"]
            lines.append(
                f"| {budget_k} | {fraction:.4f} | {values['budget_gpu_hours']:.3f} | "
                f"{values['n_candidates']} |"
            )
    lines += ["", "## Uyarılar", ""]
    lines.extend(f"- {warning}" for warning in summary["warnings"])
    if not summary["warnings"]:
        lines.append("- Veri tutarsızlığı veya beklenen epoch alt sınırının altında aday yok.")
    lines += [
        "",
        "Yöntem adları: Spearman sıra korelasyonu, Kendall sıra korelasyonu ve "
        "Efron percentile bootstrap.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def analyze(experiment_dirs, output_dir):
    candidates, input_files, warnings, hits_resolved, proposal_count = _load_candidates(
        experiment_dirs
    )
    if not candidates:
        raise ValueError("No unique evaluated candidates found")
    k_min = min(candidate["epochs"] for candidate in candidates)
    max_k = min(MAX_PLOT_EPOCHS, max(candidate["epochs"] for candidate in candidates))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    rows = []
    for group_name in ("pooled",) + ALGORITHMS:
        group_candidates = (
            candidates if group_name == "pooled"
            else [candidate for candidate in candidates
                  if candidate["algorithm"] == group_name]
        )
        for k in range(1, max_k + 1):
            subset_flag = k > k_min
            selected = (
                [candidate for candidate in group_candidates if candidate["epochs"] >= k]
                if subset_flag else group_candidates
            )
            for signal in SIGNALS:
                rows.append(_metric_row(
                    group_name, selected, group_candidates, k, subset_flag, signal, rng
                ))

    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_rows = [
        {key: _json_value(row[key]) for key in CSV_COLUMNS}
        for row in rows
    ]
    pd.DataFrame(csv_rows, columns=CSV_COLUMNS).to_csv(
        output_dir / "rank_stability.csv", index=False
    )
    summary = _summary(
        candidates, rows, input_files, warnings, hits_resolved, proposal_count, k_min
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _plot_rho(rows, k_min, output_dir / "rho_vs_k.png")
    _plot_regret(rows, k_min, output_dir / "regret_vs_k.png")
    _write_readme(summary, output_dir / "README.md")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read-only epoch-wise rank stability analysis of NAS results."
    )
    parser.add_argument(
        "experiment_dir", nargs="+", type=Path,
        help="Experiment or study directories; each is searched recursively for results.csv.",
    )
    parser.add_argument(
        "--output", required=True, type=Path,
        help="Directory for CSV, JSON, plots, and README outputs.",
    )
    args = parser.parse_args(argv)
    try:
        analyze(args.experiment_dir, args.output)
    except (OSError, ValueError, json.JSONDecodeError, pd.errors.ParserError) as exc:
        print(f"rank_stability: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
