"""Patent queue order. A finished prefix stays balanced across domains."""

from __future__ import annotations

from typing import Any


def interleave_by_domain(patents: list[dict[str, Any]], domains: list[str]) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {domain: [] for domain in domains}
    rest: list[dict[str, Any]] = []
    for patent in patents:
        domain = str(patent.get("domain") or "")
        if domain in buckets:
            buckets[domain].append(patent)
        else:
            rest.append(patent)
    ordered: list[dict[str, Any]] = []
    while any(buckets[domain] for domain in domains):
        for domain in domains:
            if buckets[domain]:
                ordered.append(buckets[domain].pop(0))
    return ordered + rest
