"""E1: initial versus best-U metrics, Sharma comparison, and U trajectories."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from patentagent.analysis.common import load_states, require_states, score_of
from patentagent.analysis.figures import apply_style, save
from patentagent.analysis.stats import bootstrap_ci, fmt, paired_wilcoxon, write_csv, write_latex
from patentagent.metrics import UTILITY_KEYS

METRICS = list(UTILITY_KEYS) + ["U"]


def _sharma(root: Path) -> dict[str, dict]:
    path = root / "data" / "reference" / "sharma_table2.csv"
    if not path.exists():
        print(f"Sharma Table II file is missing at {path}. Comparison columns will be blank.")
        return {}
    import csv

    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["metric"]] = row
    return rows


def _pct(initial: float, final: float) -> float | None:
    if initial == 0:
        return None
    return 100.0 * (final - initial) / abs(initial)


def _means(states: list[dict], which: str) -> dict[str, float]:
    return {
        metric: float(np.mean([float(score_of(state, which)[metric]) for state in states]))
        for metric in METRICS
    }


def run_e1(run_dir: Path, results: Path, config: dict, root: Path) -> dict:
    guided = require_states(run_dir, "score_guided")
    naive = load_states(run_dir, "naive")
    sharma = _sharma(root)
    rows = []
    tests = {}
    groups = {"all": guided}
    for domain in config["data"]["domains"]:
        subset = [state for state in guided if state.get("domain") == domain]
        if subset:
            groups[domain] = subset
    for group, states in groups.items():
        initial = _means(states, "initial")
        best = _means(states, "best")
        last = _means(states, "final")
        for metric in METRICS:
            paper = sharma.get(metric, {})
            rows.append(
                {
                    "group": group,
                    "metric": metric,
                    "n": len(states),
                    "initial": initial[metric],
                    "best_u_claim": best[metric],
                    "last_claim": last[metric],
                    "pct_change_best": _pct(initial[metric], best[metric]),
                    "sharma_initial": paper.get("initial") or "",
                    "sharma_final": paper.get("final") or "",
                    "sharma_pct_change": paper.get("pct_change") or "",
                }
            )
        if group == "all":
            for metric in METRICS:
                tests[metric] = paired_wilcoxon(
                    [float(score_of(state, "initial")[metric]) for state in states],
                    [float(score_of(state, "best")[metric]) for state in states],
                )
    write_csv(results / "e1_metrics.csv", rows)
    headers = ["Metric", "Initial", "Best-U", "Change %", "Sharma %"]
    latex_rows = []
    for row in rows:
        if row["group"] != "all":
            continue
        latex_rows.append(
            [
                row["metric"],
                fmt(row["initial"]),
                fmt(row["best_u_claim"]),
                fmt(row["pct_change_best"], 1),
                row["sharma_pct_change"],
            ]
        )
    write_latex(results / "e1_metrics.tex", headers, latex_rows)
    _plot_trajectories(guided, naive, results / "e1_utility.pdf", config)
    return {"table_rows": len(rows), "wilcoxon_best_vs_initial": tests, "n_score_guided": len(guided)}


def _series(states: list[dict]) -> list[list[float]]:
    return [[float(row["scores"]["U"]) for row in state["iterations"]] for state in states]


def _plot_trajectories(guided, naive, path: Path, config: dict) -> None:
    import matplotlib.pyplot as plt

    width, height = apply_style(config)
    fig, ax = plt.subplots(figsize=(width, height))
    resamples = int(config["analysis"]["bootstrap_resamples"])
    seed = int(config["analysis"]["bootstrap_seed"])
    for states, label in ((guided, "score-guided"), (naive, "naive")):
        if not states:
            continue
        series = _series(states)
        length = max(len(row) for row in series)
        means, los, his = [], [], []
        for step in range(length):
            values = [row[step] for row in series if len(row) > step]
            estimate = bootstrap_ci(values, resamples, seed + step)
            means.append(estimate["mean"])
            los.append(estimate["lo"])
            his.append(estimate["hi"])
        xs = list(range(length))
        ax.plot(xs, means, label=label)
        ax.fill_between(xs, los, his, alpha=0.2)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Mean U")
    ax.legend(frameon=False)
    save(fig, path)
