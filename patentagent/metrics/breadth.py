"""Breadth: lexical generality, modifier sparsity, and the effective-breadth penalty."""

from __future__ import annotations

from typing import Any

import numpy as np

from patentagent.metrics.features import as_vector, clip01, iter_entities


def _mean(values: list[float], empty: float) -> float:
    if not values:
        return empty
    return float(sum(values) / len(values))


def score_breadth(
    features: dict[str, Any],
    initial_features: dict[str, Any] | None,
    config: dict[str, Any],
    is_initial: bool,
) -> tuple[float, dict[str, Any]]:
    settings = config["metrics"]["breadth"]
    generalities: list[float] = []
    modifiers = 0
    nouns = 0
    per_element = []
    for index, element in enumerate(features["elements"], start=1):
        gens = [float(token["generality"]) for token in element["noun_tokens"]]
        generalities.extend(gens)
        modifiers += int(element["modifier_count"])
        nouns += int(element["noun_token_count"])
        per_element.append(
            {
                "index": index,
                "generality": _mean(gens, float(settings["empty_lexical"])),
                "observability": _mean(
                    [float(entity["observability"]) for entity in element["entities"]],
                    float(config["metrics"]["detectability"]["default_observability"]),
                ),
                "tokens": max(1, len(element.get("entities") or []) + int(element["noun_token_count"])),
            }
        )
    lexical = _mean(generalities, float(settings["empty_lexical"]))
    if nouns == 0:
        modifier = float(settings["empty_modifier"])
    else:
        modifier = clip01(1.0 - min(1.0, modifiers / (nouns * float(settings["modifier_norm"]))))
    effective, effective_detail = _effective(features, initial_features, settings, is_initial)
    parts = [clip01(lexical), clip01(modifier), clip01(effective)]
    score = float(sum(parts) / len(parts))
    return score, {
        "B_lexical": parts[0],
        "B_modifier": parts[1],
        "B_effective": parts[2],
        "B_effective_detail": effective_detail,
        "per_element": per_element,
    }


def _effective(features, initial_features, settings, is_initial: bool) -> tuple[float, dict[str, Any]]:
    if is_initial or initial_features is None:
        return 1.0, {"similarities": [], "penalty_applied": False}
    current = iter_entities(features)
    original = iter_entities(initial_features)
    if not current:
        return float(settings["empty_effective"]), {"similarities": [], "penalty_applied": False}
    original_norms = {entity["norm"] for entity in original}
    original_vecs = [as_vector(entity) for entity in original if as_vector(entity).size]
    similarities: list[float] = []
    for entity in current:
        if entity["norm"] in original_norms:
            similarities.append(1.0)
            continue
        vector = as_vector(entity)
        if not original_vecs or vector.size == 0:
            similarities.append(0.0)
            continue
        sims = [float(np.dot(vector, other)) for other in original_vecs if other.shape == vector.shape]
        similarities.append(max(sims) if sims else 0.0)
    mean = float(sum(similarities) / len(similarities))
    floor = float(settings["min_effective_similarity"])
    penalty = False
    if settings.get("effective_penalty") == "multiply_by_min" and similarities and min(similarities) < floor:
        mean *= min(similarities)
        penalty = True
    return clip01(mean), {"similarities": similarities, "penalty_applied": penalty}
