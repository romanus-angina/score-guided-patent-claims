"""Single-shot, naive, and score-guided claim loops. All three share one initial claim."""

from __future__ import annotations

import logging
from typing import Any

from patentagent.claim import canonicalize_claim
from patentagent.compiler import compile_edit, initial_messages, naive_messages
from patentagent.compliance import constraint_lines, review_claim
from patentagent.dkg import extract_dkg
from patentagent.llm import BudgetExceeded, RunContext, call_llm, timed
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
    from patentagent.scoring_pool import score_if_pooled

    return score_if_pooled(claim, dkg, initial, run_ctx, is_initial)


def _usage(result) -> dict[str, Any]:
    return {
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "cost_usd": result.cost_usd,
        "cache_hit": result.cache_hit,
    }


def edit_outcome(changed: bool, previous_u: float, new_u: float) -> str:
    if not changed:
        return "no change"
    return f"U changed by {new_u - previous_u:+.3f}"


def _attempt_lines(attempts: list[dict[str, Any]]) -> list[str]:
    lines = []
    for attempt in attempts[-2:]:
        targets = attempt.get("target_metrics") or []
        outcome = str(attempt.get("outcome") or "")
        if targets:
            lines.append(f"Targets {', '.join(targets)}: {outcome}")
        else:
            lines.append(outcome)
    return lines


def _prior_attempts(state: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for step in state["iterations"]:
        rows.extend(step.get("attempts") or [])
    return rows


def _tabu_metrics(state: dict[str, Any], iteration: int, span: int) -> list[str]:
    banned: list[str] = []
    for step in state["iterations"]:
        for attempt in step.get("attempts") or []:
            if not attempt.get("noop"):
                continue
            origin = int(attempt["iteration"])
            if origin < iteration <= origin + span:
                banned.extend(attempt.get("target_metrics") or [])
    return banned


def _improve_history(state: dict[str, Any]) -> list[list[str]]:
    rows = []
    for step in state["iterations"]:
        priority = step.get("priority") or {}
        if priority:
            rows.append(list(priority.get("improve") or []))
    return rows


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
    noop_retries = int(run_ctx.config["loop"]["noop_retries"]) if condition == "score_guided" else 0
    tabu_span = int(run_ctx.config["orchestrator"]["tabu_iterations"])
    for iteration in range(1, max_iters + 1):
        if iteration in {int(row["iteration"]) for row in state["iterations"]}:
            continue
        previous = state["iterations"][-1]
        claim = previous["claim"]
        previous_u = float(previous["scores"]["U"])
        iter_ctx = ctx.child(iteration=iteration)
        attempts: list[dict[str, Any]] = []
        tabu_extra: list[str] = []
        retries_left = noop_retries
        priority = None
        scored: dict[str, Any] = {}
        input_tokens = 0
        output_tokens = 0
        cost_usd = 0.0
        while True:
            slot = len(attempts)
            if condition == "score_guided":
                history = [row["scores"] for row in state["iterations"]]
                with timed("orchestrate", iter_ctx):
                    priority = priority_vector(
                        history,
                        run_ctx.config,
                        tabu=_tabu_metrics(state, iteration, tabu_span) + tabu_extra,
                        improve_history=_improve_history(state),
                    )
                messages = compile_edit(
                    patent,
                    claim,
                    dkg,
                    priority,
                    previous.get("components") or {},
                    state["constraints"],
                    iter_ctx,
                    recent_attempts=_attempt_lines(_prior_attempts(state) + attempts),
                )
                stage = "score_guided_refine"
                targets = list(priority["improve"])
            elif condition == "naive":
                priority = None
                messages = naive_messages(
                    patent,
                    claim,
                    state["constraints"],
                    recent_attempts=_attempt_lines(_prior_attempts(state) + attempts),
                )
                stage = "naive_refine"
                targets = []
            else:
                raise ValueError(f"Unknown loop condition {condition}")
            result = call_llm(stage, messages, "generator", iter_ctx, attempt=slot)
            input_tokens += result.input_tokens
            output_tokens += result.output_tokens
            cost_usd += result.cost_usd
            with timed("parse", iter_ctx):
                edited = canonicalize_claim(result.text, run_ctx.config)
            if not edited:
                edited = claim
            changed = edited != claim
            scored = _score(edited, dkg, initial_claim, iter_ctx, False)
            outcome = edit_outcome(changed, previous_u, float(scored["U"]))
            attempts.append(
                {
                    "iteration": iteration,
                    "attempt": slot,
                    "target_metrics": targets,
                    "noop": not changed,
                    "outcome": outcome,
                    "claim": edited,
                }
            )
            if changed or retries_left <= 0 or condition != "score_guided":
                break
            tabu_extra.extend(targets)
            retries_left -= 1
        edited = attempts[-1]["claim"]
        state["constraints"] = _maybe_comply(edited, iteration, state["constraints"], iter_ctx)
        state["iterations"].append(
            {
                "iteration": iteration,
                "claim": edited,
                "scores": {key: scored[key] for key in ("B", "N", "D", "F", "A", "K", "U")},
                "components": scored["components"],
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": cost_usd,
                "priority": priority,
                "noop": bool(attempts[-1]["noop"]),
                "outcome": attempts[-1]["outcome"],
                "attempts": attempts,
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
        print(f"[{index}/{len(patents)}] {patent['id']} {patent.get('domain')} {', '.join(conditions)}", flush=True)
        try:
            run_patent(patent, run_ctx, conditions, stop_eps=stop_eps)
        except BudgetExceeded:
            raise
        except Exception:
            logger.exception("Patent %s failed", patent.get("id"))
            raise


async def execute_concurrent(
    patents: list[dict[str, Any]],
    run_ctx: RunContext,
    condition: str,
    concurrency: int,
    stop_eps: float | None = None,
) -> list[str]:
    """Run patents from an interleaved queue. `concurrency` patents are in flight at once."""
    import asyncio

    conditions = resolve_conditions(condition, run_ctx.config)
    queue: asyncio.Queue = asyncio.Queue()
    for index, patent in enumerate(patents, start=1):
        await queue.put((index, patent))
    workers = max(1, concurrency)
    for _ in range(workers):
        await queue.put(None)
    failures: list[str] = []
    finished = 0
    stop = asyncio.Event()
    lock = asyncio.Lock()

    async def worker() -> None:
        nonlocal finished
        while True:
            item = await queue.get()
            try:
                if item is None:
                    return
                if stop.is_set():
                    continue
                index, patent = item
                print(
                    f"[{index}/{len(patents)}] {patent['id']} {patent.get('domain')} {', '.join(conditions)}",
                    flush=True,
                )
                try:
                    await asyncio.to_thread(run_patent, patent, run_ctx, conditions, stop_eps)
                except BudgetExceeded:
                    stop.set()
                    raise
                except Exception:
                    logger.exception("Patent %s failed", patent.get("id"))
                    failures.append(str(patent.get("id")))
                    continue
                async with lock:
                    finished += 1
                    print(f"finished {finished}/{len(patents)} {patent['id']} {patent.get('domain')}", flush=True)
            finally:
                queue.task_done()

    tasks = [asyncio.create_task(worker()) for _ in range(workers)]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, BudgetExceeded):
            raise result
        if isinstance(result, Exception):
            raise result
    if failures:
        print(f"Patents that failed and were left unfinished: {', '.join(failures)}")
    return failures
