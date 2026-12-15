"""Single-shot, naive, and score-guided claim loops. All three share one initial claim."""

from __future__ import annotations

import logging
from typing import Any

from patentagent.claim import canonicalize_claim
from patentagent.compiler import compile_edit, initial_messages, naive_messages
from patentagent.compliance import constraint_lines, review_claim
from patentagent.dkg import extract_dkg
from patentagent.llm import BudgetExceeded, RunContext, call_llm, timed
from patentagent.metrics import score_claim
from patentagent.orchestrator import priority_vector
from patentagent.storage import read_json, write_json

logger = logging.getLogger("patentagent.loop")

CONDITIONS = ("single", "naive", "score_guided", "best_of_n")


def _state_path(run_ctx: RunContext, patent_id: str, condition: str):
    return run_ctx.run_dir() / "patents" / patent_id / f"{condition}.json"


def _initial_path(run_ctx: RunContext, patent_id: str):
    return run_ctx.run_dir() / "patents" / patent_id / "initial.json"


def _clean(text: str, config: dict[str, Any]) -> str:
    with timed("parse", None):
        return canonicalize_claim(text, config)


def ensure_initial(patent: dict[str, Any], dkg: dict[str, Any], run_ctx: RunContext) -> dict[str, Any]:
    path = _initial_path(run_ctx, str(patent["id"]))
    if path.exists():
        return read_json(path)
    ctx = run_ctx.child(patent_id=str(patent["id"]), condition="shared", iteration=0)
    result = call_llm("initial_claim", initial_messages(patent, dkg), "generator", ctx)
    payload = {
        "claim": _clean(result.text, run_ctx.config),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "cache_hit": result.cache_hit,
    }
    write_json(path, payload)
    return payload


def _score(claim: str, dkg: dict[str, Any], initial: str, run_ctx: RunContext, is_initial: bool) -> dict[str, Any]:
    result = score_claim(claim, dkg, initial, run_ctx=run_ctx, is_initial=is_initial, config=run_ctx.config)
    result.pop("parsed_claim", None)
    return result


def _usage(result) -> dict[str, Any]:
    return {
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "cache_hit": result.cache_hit,
    }


def _finalize(state: dict[str, Any]) -> dict[str, Any]:
    iterations = state["iterations"]
    best = max(iterations, key=lambda row: float(row["scores"]["U"]))
    last = iterations[-1]
    state["best_claim"] = best["claim"]
    state["best_u"] = best["scores"]["U"]
    state["best_iteration"] = best["iteration"]
    state["best_scores"] = best["scores"]
    state["final_claim"] = last["claim"]
    state["final_u"] = last["scores"]["U"]
    state["final_scores"] = last["scores"]
    state["finished"] = True
    return state


def _should_stop(us: list[float], eps: float, patience: int) -> bool:
    if eps <= 0 or len(us) < patience + 1:
        return False
    deltas = [us[index] - us[index - 1] for index in range(len(us) - patience, len(us))]
    return all(delta < eps for delta in deltas)


def _maybe_comply(claim: str, iteration: int, constraints: list[str], run_ctx: RunContext) -> list[str]:
    every = int(run_ctx.config["loop"]["compliance_every"])
    if every <= 0 or iteration <= 0 or iteration % every != 0:
        return constraints
    issues = review_claim(claim, run_ctx)
    return constraint_lines(issues, constraints)


def run_condition(
    patent: dict[str, Any],
    dkg: dict[str, Any],
    initial: dict[str, Any],
    condition: str,
    run_ctx: RunContext,
    stop_eps: float | None = None,
) -> dict[str, Any]:
    patent_id = str(patent["id"])
    path = _state_path(run_ctx, patent_id, condition)
    state = read_json(path) if path.exists() else None
    if state and state.get("finished"):
        print(f"skip {patent_id} {condition}")
        return state
    if state is None:
        state = {
            "patent_id": patent_id,
            "domain": patent.get("domain"),
            "condition": condition,
            "finished": False,
            "constraints": [],
            "iterations": [],
        }
    ctx = run_ctx.child(patent_id=patent_id, condition=condition)
    done = {int(row["iteration"]) for row in state["iterations"]}
    initial_claim = initial["claim"]
    if 0 not in done:
        scored = _score(initial_claim, dkg, initial_claim, ctx.child(iteration=0), True)
        state["iterations"].append(
            {
                "iteration": 0,
                "claim": initial_claim,
                "scores": {key: scored[key] for key in ("B", "N", "D", "F", "A", "K", "U")},
                "components": scored["components"],
                "input_tokens": initial["input_tokens"] if condition == "single" else 0,
                "output_tokens": initial["output_tokens"] if condition == "single" else 0,
                "cost_usd": initial["cost_usd"] if condition == "single" else 0.0,
                "priority": None,
            }
        )
        write_json(path, state)
    if condition == "single":
        return _save(_finalize(state), path)

    eps = float(run_ctx.config["loop"]["convergence_eps"] if stop_eps is None else stop_eps)
    patience = int(run_ctx.config["loop"]["convergence_patience"])
    max_iters = int(run_ctx.config["loop"]["max_iters"])
    for iteration in range(1, max_iters + 1):
        if iteration in {int(row["iteration"]) for row in state["iterations"]}:
            continue
        previous = state["iterations"][-1]
        claim = previous["claim"]
        priority = None
        iter_ctx = ctx.child(iteration=iteration)
        if condition == "score_guided":
            history = [row["scores"] for row in state["iterations"]]
            with timed("orchestrate", iter_ctx):
                priority = priority_vector(history, run_ctx.config)
            messages = compile_edit(
                patent,
                claim,
                dkg,
                priority,
                previous.get("components") or {},
                state["constraints"],
                iter_ctx,
            )
            stage = "score_guided_refine"
        elif condition == "naive":
            messages = naive_messages(patent, claim, state["constraints"])
            stage = "naive_refine"
        else:
            raise ValueError(f"Unknown loop condition {condition}")
        result = call_llm(stage, messages, "generator", iter_ctx)
        with timed("parse", iter_ctx):
            edited = canonicalize_claim(result.text, run_ctx.config)
        if not edited:
            edited = claim
        state["constraints"] = _maybe_comply(edited, iteration, state["constraints"], iter_ctx)
        scored = _score(edited, dkg, initial_claim, iter_ctx, False)
        state["iterations"].append(
            {
                "iteration": iteration,
                "claim": edited,
                "scores": {key: scored[key] for key in ("B", "N", "D", "F", "A", "K", "U")},
                "components": scored["components"],
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "cost_usd": result.cost_usd,
                "priority": priority,
            }
        )
        write_json(path, state)
        utilities = [float(row["scores"]["U"]) for row in state["iterations"]]
        if _should_stop(utilities, eps, patience):
            logger.info("Early stop %s %s at iteration %s", patent_id, condition, iteration)
            break
    return _save(_finalize(state), path)


def run_best_of_n(patent: dict[str, Any], dkg: dict[str, Any], run_ctx: RunContext) -> dict[str, Any]:
    patent_id = str(patent["id"])
    path = _state_path(run_ctx, patent_id, "best_of_n")
    if path.exists():
        existing = read_json(path)
        if existing.get("finished"):
            print(f"skip {patent_id} best_of_n")
            return existing
    from patentagent.compiler import initial_messages as draft_messages

    samples = []
    temperature = float(run_ctx.config["best_of_n"]["temperature"])
    for iteration in range(1, int(run_ctx.config["loop"]["max_iters"]) + 1):
        ctx = run_ctx.child(patent_id=patent_id, condition="best_of_n", iteration=iteration)
        result = call_llm("best_of_n", draft_messages(patent, dkg), "generator", ctx, temperature=temperature)
        claim = canonicalize_claim(result.text, run_ctx.config)
        scored = _score(claim, dkg, claim, ctx, True)
        samples.append(
            {
                "iteration": iteration,
                "claim": claim,
                "scores": {key: scored[key] for key in ("B", "N", "D", "F", "A", "K", "U")},
                "components": scored["components"],
                **_usage(result),
                "priority": None,
            }
        )
        write_json(path, {"patent_id": patent_id, "condition": "best_of_n", "finished": False, "iterations": samples})
    best = max(samples, key=lambda row: float(row["scores"]["U"]))
    state = {
        "patent_id": patent_id,
        "domain": patent.get("domain"),
        "condition": "best_of_n",
        "finished": True,
        "constraints": [],
        "iterations": samples,
        "best_claim": best["claim"],
        "best_u": best["scores"]["U"],
        "best_iteration": best["iteration"],
        "best_scores": best["scores"],
        "final_claim": best["claim"],
        "final_u": best["scores"]["U"],
        "final_scores": best["scores"],
    }
    return _save(state, path)


def _save(state: dict[str, Any], path) -> dict[str, Any]:
    write_json(path, state)
    return state


def run_patent(
    patent: dict[str, Any],
    run_ctx: RunContext,
    conditions: list[str],
    stop_eps: float | None = None,
) -> None:
    dkg = extract_dkg(patent, run_ctx)
    initial = ensure_initial(patent, dkg, run_ctx)
    for condition in conditions:
        if condition == "best_of_n":
            run_best_of_n(patent, dkg, run_ctx)
        else:
            run_condition(patent, dkg, initial, condition, run_ctx, stop_eps=stop_eps)


def resolve_conditions(name: str, config: dict[str, Any]) -> list[str]:
    if name == "all":
        chosen = ["single", "naive", "score_guided"]
        if config["best_of_n"]["enabled"]:
            chosen.append("best_of_n")
        return chosen
    if name not in CONDITIONS:
        raise ValueError(f"Unknown condition {name}")
    return [name]


def execute(
    patents: list[dict[str, Any]],
    run_ctx: RunContext,
    condition: str,
    stop_eps: float | None = None,
) -> None:
    conditions = resolve_conditions(condition, run_ctx.config)
    for index, patent in enumerate(patents, start=1):
        print(f"[{index}/{len(patents)}] {patent['id']} {patent.get('domain')} {', '.join(conditions)}")
        try:
            run_patent(patent, run_ctx, conditions, stop_eps=stop_eps)
        except BudgetExceeded:
            raise
        except Exception:
            logger.exception("Patent %s failed", patent.get("id"))
            raise
