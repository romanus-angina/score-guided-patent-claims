"""Rule-based optimization priority vector.

This is a deliberate deviation from Sharma (2026), which uses an LLM orchestrator.
Stagnation is computed per metric. A single global factor would not change which
metrics are selected. PRESERVE means the metric's contribution to U fell, and it
takes precedence over IMPROVE.
"""

from __future__ import annotations

from typing import Any


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _contribution(metric: str, score: float, higher_is_better: set[str]) -> float:
    return score if metric in higher_is_better else 1.0 - score


def priority_vector(history: list[dict[str, float]], config: dict[str, Any]) -> dict[str, Any]:
    settings = config["orchestrator"]
    metrics = list(settings["metrics"])
    higher = set(settings["higher_is_better"])
    current = history[-1]
    headroom = {
        metric: (1.0 - float(current[metric])) if metric in higher else float(current[metric])
        for metric in metrics
    }
    window = int(settings["stagnation_window"])
    eps = float(settings["stagnation_eps"])
    stagnation: dict[str, float] = {}
    for metric in metrics:
        if len(history) < 2:
            stagnation[metric] = 1.0
            continue
        recent = history[-(window + 1) :]
        deltas = []
        for previous, nxt in zip(recent, recent[1:]):
            deltas.append(_contribution(metric, float(nxt[metric]), higher) - _contribution(metric, float(previous[metric]), higher))
        mean_delta = sum(deltas) / len(deltas) if deltas else 0.0
        stagnation[metric] = 1.0 - _clip(mean_delta / eps if eps else 0.0, 0.0, 1.0)
    floor = float(settings["stagnation_floor"])
    span = float(settings["stagnation_span"])
    priority = {
        metric: headroom[metric] * (floor + span * stagnation[metric])
        for metric in metrics
    }
    preserve: list[str] = []
    drop = float(settings["preserve_drop"])
    if len(history) >= 2:
        previous = history[-2]
        for metric in metrics:
            delta = _contribution(metric, float(current[metric]), higher) - _contribution(
                metric, float(previous[metric]), higher
            )
            if delta < -drop:
                preserve.append(metric)
    ranked = sorted(metrics, key=lambda metric: (-priority[metric], metrics.index(metric)))
    improve = [metric for metric in ranked if metric not in preserve][: int(settings["n_improve"])]
    labels = {}
    for metric in metrics:
        if metric in preserve:
            labels[metric] = "PRESERVE"
        elif metric in improve:
            labels[metric] = "IMPROVE"
        else:
            labels[metric] = "HOLD"
    return {
        "labels": labels,
        "headroom": headroom,
        "stagnation": stagnation,
        "priority": priority,
        "improve": improve,
        "preserve": preserve,
    }
