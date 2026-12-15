"""Pairwise outside judge. A condition wins only if it wins both presentation orders."""

from __future__ import annotations

import logging
from typing import Any

from patentagent.claim import canonicalize_claim
from patentagent.llm import RunContext, _note_judge_sampling, call_llm
from patentagent.metrics.features import ElementCache, as_vector, build_features, iter_entities
from patentagent.storage import read_json, write_json
from patentagent.tokens import count_tokens, truncate_tokens

logger = logging.getLogger("patentagent.judge")

PAIRS = (("score_guided", "single"), ("score_guided", "naive"), ("naive", "single"))


def _messages(title: str, summary: str, claim_a: str, claim_b: str, criteria: list[str]) -> list[dict[str, str]]:
    rubric = "\n".join(f"{index}. {name}" for index, name in enumerate(criteria, start=1))
    score_hint = ", ".join(f'"{name}": {{"A": 1, "B": 1}}' for name in criteria)
    return [
        {
            "role": "system",
            "content": "You compare two patent claims of the same invention and return only JSON.",
        },
        {
            "role": "user",
            "content": (
                "Compare Claim A and Claim B. Score each claim from 1 to 5 on every criterion. "
                "Pick a winner only when one claim is clearly better overall; otherwise return tie.\n"
                f"Criteria:\n{rubric}\n\n"
                "Return JSON: "
                '{"winner": "A"|"B"|"tie", "scores": {' + score_hint + '}, "rationale": "..."}\n\n'
                f"Title: {title}\nSummary: {summary}\n\nClaim A:\n{claim_a}\n\nClaim B:\n{claim_b}"
            ),
        },
    ]


def _context(patent: dict[str, Any], config: dict[str, Any]) -> tuple[str, str]:
    encoding = config["llm"]["encoding"]
    limit = int(config["judge"]["judge_context_tokens"])
    title = str(patent.get("title") or "")
    title_tokens = count_tokens(title, encoding)
    summary = truncate_tokens(str(patent.get("summary") or ""), max(0, limit - title_tokens), encoding)
    return title, summary


def _winner(parsed: Any) -> str:
    if not isinstance(parsed, dict):
        return "tie"
    winner = str(parsed.get("winner") or "tie").strip().upper()
    if winner in {"A", "B"}:
        return winner
    return "tie"


def _pair_winner(first: str, second: str, left: str, right: str) -> str:
    """first/second are A/B/tie. In the second call the claims were swapped."""
    left_wins = first == "A" and second == "B"
    right_wins = first == "B" and second == "A"
    if left_wins:
        return left
    if right_wins:
        return right
    return "tie"


def _entities(text: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    features = build_features(text, {"nodes": []}, config, ElementCache(None, "coverage"))
    return iter_entities(features)


def _lemma_match(entity: dict[str, Any], other: dict[str, Any], threshold: float) -> bool:
    del threshold
    return bool(entity.get("lemma")) and entity.get("lemma") == other.get("lemma")


def _lenient_match(entity: dict[str, Any], other: dict[str, Any], threshold: float) -> bool:
    if entity.get("norm") == other.get("norm") or (
        entity.get("lemma") and entity.get("lemma") == other.get("lemma")
    ):
        return True
    vector = as_vector(entity)
    other_vector = as_vector(other)
    return bool(vector.size) and other_vector.shape == vector.shape and float(vector @ other_vector) >= threshold


def _rate(source: list[dict[str, Any]], target: list[dict[str, Any]], predicate) -> float | None:
    if not source:
        return None
    hits = sum(1 for entity in source if any(predicate(entity, other) for other in target))
    return hits / len(source)


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None:
        return None
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def coverage_from_entities(
    generated: list[dict[str, Any]],
    filed: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, float | None]:
    threshold = float(config["judge"]["entity_match_threshold"])

    def pack(matcher) -> dict[str, float | None]:
        # Recall: filed Claim 1 entities found in the generated claim.
        # Precision: generated entities found in filed Claim 1.
        recall = _rate(filed, generated, lambda entity, other: matcher(entity, other, threshold))
        precision = _rate(generated, filed, lambda entity, other: matcher(entity, other, threshold))
        return {"recall": recall, "precision": precision, "f1": _f1(precision, recall)}

    lenient = pack(_lenient_match)
    strict = pack(_lemma_match)
    return {
        "lenient_recall": lenient["recall"],
        "lenient_precision": lenient["precision"],
        "lenient_f1": lenient["f1"],
        "strict_recall": strict["recall"],
        "strict_precision": strict["precision"],
        "strict_f1": strict["f1"],
    }


def coverage_report(generated: str, filed: str, config: dict[str, Any]) -> dict[str, float | None]:
    if not generated.strip() or not filed.strip():
        return coverage_from_entities([], [], config)
    return coverage_from_entities(_entities(generated, config), _entities(filed, config), config)


def _same_claim(left: str, right: str, config: dict[str, Any]) -> bool:
    return canonicalize_claim(left, config) == canonicalize_claim(right, config)


def _claim_for(state: dict[str, Any], condition: str) -> str:
    # The judged score-guided claim is the best-U claim. Final vs best-U is not a judge pair.
    if condition == "score_guided":
        return str(state.get("best_claim") or "")
    return str(state.get("final_claim") or "")


def _load_condition(run_ctx: RunContext, patent_id: str, condition: str) -> dict[str, Any] | None:
    path = run_ctx.run_dir() / "patents" / patent_id / f"{condition}.json"
    if not path.exists():
        return None
    return read_json(path)


def judge_patent(patent: dict[str, Any], run_ctx: RunContext, held: dict[str, Any]) -> dict[str, Any]:
    patent_id = str(patent["id"])
    path = run_ctx.run_dir() / "judgments" / f"{patent_id}.json"
    if path.exists():
        existing = read_json(path)
        if existing.get("finished"):
            print(f"skip judge {patent_id}")
            return existing
    states = {name: _load_condition(run_ctx, patent_id, name) for name, _ in PAIRS}
    states["single"] = states.get("single") or _load_condition(run_ctx, patent_id, "single")
    claims = {}
    for name in ("single", "naive", "score_guided"):
        state = _load_condition(run_ctx, patent_id, name)
        claims[name] = _claim_for(state, name) if state else ""
    title, summary = _context(patent, run_ctx.config)
    criteria = list(run_ctx.config["judge"]["criteria"])
    encoding = run_ctx.config["llm"]["encoding"]
    lengths = {name: count_tokens(text, encoding) for name, text in claims.items()}
    filed = str((held.get(patent_id) or {}).get("claim_1") or "")
    cover = {
        name: coverage_report(text, filed, run_ctx.config) if text else None
        for name, text in claims.items()
    }
    comparisons = []
    identical_ties = 0
    for left, right in PAIRS:
        if not claims.get(left) or not claims.get(right):
            comparisons.append({"pair": [left, right], "winner": None, "skipped": True, "identical": False})
            continue
        if _same_claim(claims[left], claims[right], run_ctx.config):
            identical_ties += 1
            comparisons.append(
                {
                    "pair": [left, right],
                    "winner": "tie",
                    "orders": [],
                    "skipped": False,
                    "identical": True,
                }
            )
            continue
        orders = []
        for order, (first, second) in enumerate(((left, right), (right, left)), start=1):
            ctx = run_ctx.child(patent_id=patent_id, condition=f"{left}_vs_{right}", iteration=order)
            try:
                result = call_llm(
                    "judge",
                    _messages(title, summary, claims[first], claims[second], criteria),
                    "judge",
                    ctx,
                    response_format={"type": "json_object"},
                )
                orders.append(
                    {
                        "a": first,
                        "b": second,
                        "winner_label": _winner(result.parsed),
                        "raw": result.parsed,
                        "cost_usd": result.cost_usd,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                    }
                )
            except Exception as exc:
                logger.warning("Judge failed for %s order %s: %s", patent_id, order, exc)
                orders.append({"a": first, "b": second, "winner_label": "tie", "error": str(exc), "raw": None})
        winner = _pair_winner(orders[0]["winner_label"], orders[1]["winner_label"], left, right)
        comparisons.append(
            {"pair": [left, right], "winner": winner, "orders": orders, "skipped": False, "identical": False}
        )
    guided = _load_condition(run_ctx, patent_id, "score_guided") or {}
    iterations = guided.get("iterations") or []
    initial_b = float(iterations[0]["scores"]["B"]) if iterations else None
    best_b = float((guided.get("best_scores") or {}).get("B")) if guided.get("best_scores") else None
    delta = None if initial_b is None or best_b is None else best_b - initial_b
    threshold = float(run_ctx.config["judge"]["gaming_b_delta"])
    flags = []
    if delta is not None and delta > threshold:
        for comparison in comparisons:
            pair = comparison.get("pair") or []
            if comparison.get("winner") in {"single", "naive"} and "score_guided" in pair:
                rationale = []
                for order in comparison.get("orders") or []:
                    raw = order.get("raw") or {}
                    if isinstance(raw, dict) and raw.get("rationale"):
                        rationale.append(str(raw["rationale"]))
                flags.append(
                    {
                        "pair": pair,
                        "winner": comparison["winner"],
                        "b_initial": initial_b,
                        "b_best": best_b,
                        "b_delta": delta,
                        "rationale": " ".join(rationale),
                    }
                )
    payload = {
        "patent_id": patent_id,
        "domain": patent.get("domain"),
        "finished": True,
        "claims": claims,
        "judged_score_guided": "best_u",
        "lengths": lengths,
        "coverage": cover,
        "comparisons": comparisons,
        "n_identical_ties": identical_ties,
        "gaming_flags": flags,
        "b_initial": initial_b,
        "b_best": best_b,
    }
    write_json(path, payload)
    return payload


def _judge_concurrency(run_ctx: RunContext) -> int:
    return max(1, int(run_ctx.config["judge"].get("concurrency") or 1))


async def judge_run_async(patents: list[dict[str, Any]], run_ctx: RunContext) -> None:
    import asyncio

    from patentagent.data import load_held_out

    _note_judge_sampling(run_ctx)
    held = load_held_out(run_ctx.resolved_root())
    semaphore = asyncio.Semaphore(_judge_concurrency(run_ctx))
    identical = 0

    async def one(index: int, patent: dict[str, Any]) -> dict[str, Any]:
        async with semaphore:
            print(f"[judge {index}/{len(patents)}] {patent['id']}", flush=True)
            return await asyncio.to_thread(judge_patent, patent, run_ctx, held)

    payloads = await asyncio.gather(*(one(index, patent) for index, patent in enumerate(patents, start=1)))
    for payload in payloads:
        identical += int(payload.get("n_identical_ties") or 0)
    print(f"Identical-claim ties (no judge call): {identical}")


def judge_run(patents: list[dict[str, Any]], run_ctx: RunContext) -> None:
    import asyncio

    asyncio.run(judge_run_async(patents, run_ctx))
