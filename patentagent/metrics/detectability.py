"""Detectability: mean observability of claim entities."""

from __future__ import annotations

from typing import Any

from patentagent.metrics.features import iter_entities


def score_detectability(features: dict[str, Any], config: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    default = float(config["metrics"]["detectability"]["default_observability"])
    scores = [float(entity["observability"]) for entity in iter_entities(features)]
    if not scores:
        value = default if config["metrics"]["detectability"].get("empty_score") is None else float(
            config["metrics"]["detectability"]["empty_score"]
        )
    else:
        value = float(sum(scores) / len(scores))
    return value, {"D_entity_scores": scores}
