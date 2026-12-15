"""Local six-metric scoring. No LLM calls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from patentagent.claim import parse_claim
from patentagent.config import load_config
from patentagent.llm import timed
from patentagent.metrics.abstraction import score_abstraction
from patentagent.metrics.breadth import score_breadth
from patentagent.metrics.complexity import score_complexity
from patentagent.metrics.detectability import score_detectability
from patentagent.metrics.features import ElementCache, build_features
from patentagent.metrics.fidelity import score_fidelity
from patentagent.metrics.novelty import score_novelty
from patentagent.storage import write_json

UTILITY_KEYS = ("B", "N", "F", "D", "A", "K")


def utility(scores: dict[str, float]) -> float:
    return (
        scores["B"] + scores["N"] + scores["F"] + scores["D"] + (1.0 - scores["A"]) + (1.0 - scores["K"])
    ) / 6.0


def _cache_for(run_ctx: Any, dkg: dict[str, Any]) -> ElementCache:
    fingerprint = hashlib.sha256(
        json.dumps(dkg.get("nodes", []), sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:16]
    path: Path | None = None
    if run_ctx is not None and run_ctx.patent_id:
        path = run_ctx.run_dir() / "element_cache" / f"{run_ctx.patent_id}.json"
    return ElementCache(path, fingerprint)


def score_claim(
    claim_text: str,
    dkg: dict[str, Any],
    initial_claim: str | None,
    run_ctx: Any = None,
    is_initial: bool = False,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = config or (run_ctx.config if run_ctx is not None else load_config())
    parsed = parse_claim(claim_text, cfg)
    cache = _cache_for(run_ctx, dkg or {})
    before = cache.snapshot()

    def _features(text: str) -> dict[str, Any]:
        return build_features(text, dkg or {}, cfg, cache)

    timings: dict[str, float] = {}
    with timed("score_features", run_ctx) as box:
        features = _features(claim_text)
        initial_features = None
        same = initial_claim is not None and parse_claim(initial_claim, cfg).render() == parsed.render()
        if initial_claim and not is_initial and not same:
            initial_features = _features(initial_claim)
    timings["features"] = float(box["latency_s"])

    with timed("metric_breadth", run_ctx) as box:
        breadth, breadth_parts = score_breadth(
            features, initial_features, cfg, is_initial or initial_claim is None or same
        )
    timings["B"] = float(box["latency_s"])

    with timed("metric_novelty", run_ctx) as box:
        novelty, novelty_parts = score_novelty(features, dkg or {}, cfg)
    timings["N"] = float(box["latency_s"])

    with timed("metric_detectability", run_ctx) as box:
        detectability, detect_parts = score_detectability(features, cfg)
    timings["D"] = float(box["latency_s"])

    with timed("metric_fidelity", run_ctx) as box:
        fidelity, fidelity_parts = score_fidelity(claim_text, parsed, cfg)
    timings["F"] = float(box["latency_s"])

    with timed("metric_abstraction", run_ctx) as box:
        abstraction, abstraction_parts = score_abstraction(claim_text, parsed, features, dkg or {}, cfg)
    timings["A"] = float(box["latency_s"])

    with timed("metric_complexity", run_ctx) as box:
        complexity, complexity_parts = score_complexity(claim_text, cfg)
    timings["K"] = float(box["latency_s"])

    scores = {
        "B": breadth,
        "N": novelty,
        "D": detectability,
        "F": fidelity,
        "A": abstraction,
        "K": complexity,
    }
    scores["U"] = utility(scores)
    hits, misses, saved = cache.delta(before)
    cache.save()
    if run_ctx is not None:
        with timed("element_cache", run_ctx, hits=hits, misses=misses, time_saved_s=saved):
            pass
    return {
        **scores,
        "components": {
            **breadth_parts,
            **novelty_parts,
            **detect_parts,
            **fidelity_parts,
            **abstraction_parts,
            **complexity_parts,
        },
        "timings_s": timings,
        "cache": {"hits": hits, "misses": misses, "time_saved_s": saved},
        "parsed_claim": parsed.render(),
    }


def dump_element_cache_note(path: Path, payload: dict[str, Any]) -> None:
    write_json(path, payload)
