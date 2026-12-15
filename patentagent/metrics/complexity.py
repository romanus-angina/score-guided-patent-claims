"""Complexity: length, dependency depth, and wherein-style clauses."""

from __future__ import annotations

from typing import Any

from patentagent.config import load_config
from patentagent.localmodels import parse
from patentagent.tokens import count_tokens


def _depth(doc) -> int:
    maximum = 0
    for token in doc:
        depth = 0
        current = token
        seen: set[int] = set()
        while current.head is not current and current.i not in seen:
            seen.add(current.i)
            current = current.head
            depth += 1
            if depth > 100:
                break
        maximum = max(maximum, depth)
    return maximum


def score_complexity(claim_text: str, config: dict[str, Any] | None = None) -> tuple[float, dict[str, Any]]:
    cfg = config or load_config()
    settings = cfg["metrics"]["complexity"]
    doc = parse(claim_text)
    length = count_tokens(claim_text, cfg["llm"]["encoding"])
    depth = _depth(doc)
    lowered = claim_text.lower()
    clauses = sum(lowered.count(marker) for marker in settings["clause_markers"])
    length_part = min(1.0, length / float(settings["length_norm"]))
    depth_part = min(1.0, depth / float(settings["depth_norm"]))
    clause_part = min(1.0, clauses / float(settings["clause_norm"]))
    score = (length_part + depth_part + clause_part) / 3.0
    return score, {
        "K_length": length_part,
        "K_depth": depth_part,
        "K_clauses": clause_part,
        "K_tokens": length,
        "K_tree_depth": depth,
        "K_clause_count": clauses,
    }
