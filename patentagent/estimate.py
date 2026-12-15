"""Dry-run call and dollar estimates from config. No API calls."""

from __future__ import annotations

from typing import Any

from patentagent.llm import cost_usd


def _calls(n_patents: int, iters: int, compliance_every: int, best_of_n: bool) -> dict[str, int]:
    compliance = iters // compliance_every if compliance_every else 0
    plan = {
        "dkg_extract": n_patents,
        "initial_claim": n_patents,
        "naive_refine": n_patents * iters,
        "score_guided_refine": n_patents * iters,
        "compliance": n_patents * compliance * 2,
        "judge": n_patents * 3 * 2,
    }
    if best_of_n:
        plan["best_of_n"] = n_patents * iters
    return plan


def _stage_cost(stage: str, count: int, config: dict[str, Any]) -> dict[str, float | int | str]:
    tokens = config["estimate"]["tokens"][stage]
    model_role = "judge" if stage == "judge" else "generator"
    model = config["models"][model_role]
    one = cost_usd(model, int(tokens["input"]), int(tokens["output"]), config["prices"])
    return {
        "stage": stage,
        "model": model,
        "calls": count,
        "input_tokens": count * int(tokens["input"]),
        "output_tokens": count * int(tokens["output"]),
        "usd": count * one,
    }


def plan_cost(config: dict[str, Any], n_patents: int | None = None, iters: int | None = None) -> dict[str, Any]:
    domains = config["data"]["domains"]
    n = int(config["data"]["n_per_domain"]) * len(domains) if n_patents is None else int(n_patents)
    iterations = int(config["loop"]["max_iters"] if iters is None else iters)
    calls = _calls(
        n,
        iterations,
        int(config["loop"]["compliance_every"]),
        bool(config["best_of_n"]["enabled"]),
    )
    rows = [_stage_cost(stage, count, config) for stage, count in calls.items() if count]
    by_provider: dict[str, float] = {}
    for row in rows:
        provider = str(row["model"]).split("/", 1)[0]
        by_provider[provider] = by_provider.get(provider, 0.0) + float(row["usd"])
    return {
        "n_patents": n,
        "iterations": iterations,
        "rows": rows,
        "usd_by_provider": by_provider,
        "usd_total": sum(by_provider.values()),
        "caps": config["budget_usd"],
    }


def format_plan(plan: dict[str, Any]) -> str:
    lines = [
        f"Patents: {plan['n_patents']}    iterations: {plan['iterations']}",
        f"{'stage':24} {'calls':>8} {'input_tok':>12} {'output_tok':>12} {'usd':>10}",
    ]
    for row in plan["rows"]:
        lines.append(
            f"{row['stage']:24} {row['calls']:8d} {row['input_tokens']:12d} "
            f"{row['output_tokens']:12d} {row['usd']:10.4f}"
        )
    lines.append("Provider totals:")
    for provider, amount in plan["usd_by_provider"].items():
        cap = float(plan["caps"].get(provider, 0))
        flag = "OVER CAP" if amount > cap else "within cap"
        lines.append(f"  {provider:12} ${amount:.4f}  cap ${cap:.2f}  {flag}")
    lines.append(f"Total ${plan['usd_total']:.4f}")
    return "\n".join(lines)
