"""E3: where time, tokens, and dollars go, plus the Amdahl bound."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from patentagent.analysis.common import MissingInputs, iter_calls, iter_local
from patentagent.analysis.figures import apply_style, save
from patentagent.analysis.stats import fmt, write_csv, write_latex
from patentagent.llm import provider_of


def _bucket(stage: str) -> str:
    if stage in {"initial_claim", "naive_refine", "score_guided_refine", "best_of_n"}:
        return "llm_refine"
    if stage == "dkg_extract":
        return "llm_dkg"
    if stage == "compliance":
        return "llm_compliance"
    if stage == "json_repair":
        return "llm_json_repair"
    if stage == "judge":
        return "llm_judge"
    return stage or "other"


def run_e3(run_dir: Path, results: Path, config: dict, root: Path) -> dict:
    calls = [row for row in iter_calls(run_dir) if not row.get("error")]
    local = [row for row in iter_local(run_dir) if not row.get("error")]
    if not calls and not local:
        raise MissingInputs(f"No call or local logs in {run_dir}.")
    billed = [row for row in calls if not row.get("cache_hit")]
    llm_seconds = sum(float(row.get("latency_s") or 0) for row in billed)
    local_seconds = sum(float(row.get("latency_s") or 0) for row in local)
    total_seconds = llm_seconds + local_seconds
    fraction = (llm_seconds / total_seconds) if total_seconds else 0.0
    buckets: dict[str, float] = defaultdict(float)
    for row in billed:
        buckets[_bucket(str(row.get("stage")))] += float(row.get("latency_s") or 0)
    for row in local:
        buckets[_bucket(str(row.get("stage")))] += float(row.get("latency_s") or 0)
    n_iters = max(1, sum(1 for row in calls if str(row.get("stage", "")).endswith("refine")))
    per_iter = {name: seconds / n_iters for name, seconds in buckets.items()}
    rows = [{"stage": name, "seconds_total": seconds, "seconds_per_refine": per_iter[name]} for name, seconds in sorted(per_iter.items())]
    write_csv(results / "e3_time.csv", rows)
    write_latex(
        results / "e3_time.tex",
        ["Stage", "Seconds / refine"],
        [[row["stage"], fmt(row["seconds_per_refine"], 4)] for row in rows],
    )
    _bar(per_iter, results / "e3_time.pdf", config)
    amdahl = {}
    for speedup in config["analysis"]["amdahl_s"]:
        value = float(speedup)
        if value == float("inf"):
            bound = (1.0 / fraction) if fraction else None
            label = "inf"
        else:
            bound = 1.0 / (fraction + (1.0 - fraction) / value) if fraction < 1 else value
            label = str(int(value)) if value.is_integer() else str(value)
        amdahl[label] = bound
    by_condition: dict[str, dict[str, float]] = defaultdict(lambda: {"input_tokens": 0.0, "output_tokens": 0.0, "usd": 0.0, "calls": 0.0})
    by_provider: dict[str, float] = defaultdict(float)
    for row in billed:
        condition = str(row.get("condition") or "unknown")
        bucket = by_condition[condition]
        bucket["input_tokens"] += float(row.get("input_tokens") or 0)
        bucket["output_tokens"] += float(row.get("output_tokens") or 0)
        bucket["usd"] += float(row.get("cost_usd") or 0)
        bucket["calls"] += 1
        by_provider[provider_of(str(row.get("model") or "unknown/unknown"))] += float(row.get("cost_usd") or 0)
    patents = {row.get("patent_id") for row in billed if row.get("patent_id")}
    n_patents = max(1, len(patents))
    cost_rows = []
    for condition, bucket in sorted(by_condition.items()):
        cost_rows.append(
            {
                "condition": condition,
                "calls": int(bucket["calls"]),
                "input_tokens_per_patent": bucket["input_tokens"] / n_patents,
                "output_tokens_per_patent": bucket["output_tokens"] / n_patents,
                "usd_per_patent": bucket["usd"] / n_patents,
                "usd": bucket["usd"],
            }
        )
    write_csv(results / "e3_cost.csv", cost_rows)
    global_spent = _global_spent(root)
    return {
        "llm_fraction": fraction,
        "llm_seconds": llm_seconds,
        "local_seconds": local_seconds,
        "amdahl": amdahl,
        "usd_by_provider_this_run": dict(by_provider),
        "usd_this_run": sum(by_provider.values()),
        "usd_all_runs": global_spent,
        "n_refine_calls": n_iters,
    }


def _global_spent(root: Path) -> dict[str, float]:
    spent: dict[str, float] = defaultdict(float)
    for path in (root / "runs").glob("*/calls.jsonl"):
        for row in iter_calls(path.parent):
            if row.get("cache_hit") or row.get("error"):
                continue
            model = str(row.get("model") or "")
            if not model:
                continue
            spent[provider_of(model)] += float(row.get("cost_usd") or 0)
    return dict(spent)


def _bar(per_iter: dict[str, float], path: Path, config: dict) -> None:
    width, height = apply_style(config)
    fig, ax = plt.subplots(figsize=(width, height))
    names = list(per_iter)
    values = [per_iter[name] for name in names]
    bottom = 0.0
    for name, value in zip(names, values):
        ax.bar([0], [value], bottom=bottom, label=name)
        bottom += value
    ax.set_xticks([0])
    ax.set_xticklabels(["mean refine"])
    ax.set_ylabel("Seconds")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, path)
