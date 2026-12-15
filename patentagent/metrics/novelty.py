"""Novelty: Dice overlap between claim-matched DKG nodes and the novelty subgraph."""

from __future__ import annotations

from typing import Any

from patentagent.metrics.features import iter_entities


def score_novelty(features: dict[str, Any], dkg: dict[str, Any], config: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    empty = float(config["metrics"]["novelty"]["empty_score"])
    matched = {entity["matched_node"] for entity in iter_entities(features) if entity.get("matched_node")}
    if dkg.get("novelty_nodes") is None:
        novelty = {str(node["id"]) for node in dkg.get("nodes", []) if node.get("id")}
    else:
        novelty = {str(node) for node in dkg.get("novelty_nodes", [])}
    if not matched and not novelty:
        score = empty
    else:
        score = (2.0 * len(matched & novelty)) / (len(matched) + len(novelty))
    return float(score), {
        "N_claim_nodes": sorted(matched),
        "N_novelty_nodes": sorted(novelty),
        "N_intersection": sorted(matched & novelty),
    }
