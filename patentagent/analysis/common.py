"""Shared readers for the analysis scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from patentagent.storage import read_json, read_jsonl


class MissingInputs(RuntimeError):
    pass


def load_states(run_dir: Path, condition: str) -> list[dict[str, Any]]:
    folder = run_dir / "patents"
    if not folder.exists():
        return []
    rows = []
    for path in sorted(folder.glob(f"*/{condition}.json")):
        state = read_json(path, {})
        if state.get("finished") and state.get("iterations"):
            rows.append(state)
    return rows


def require_states(run_dir: Path, condition: str) -> list[dict[str, Any]]:
    rows = load_states(run_dir, condition)
    if not rows:
        raise MissingInputs(f"No finished {condition} trajectories in {run_dir / 'patents'}.")
    return rows


def iter_calls(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl(run_dir / "calls.jsonl")


def iter_local(run_dir: Path) -> list[dict[str, Any]]:
    return read_jsonl(run_dir / "local.jsonl")


def score_of(state: dict[str, Any], which: str) -> dict[str, float]:
    if which == "initial":
        return state["iterations"][0]["scores"]
    if which == "best":
        return state.get("best_scores") or state["iterations"][-1]["scores"]
    return state.get("final_scores") or state["iterations"][-1]["scores"]


def write_numbers(results_dir: Path, numbers: dict[str, Any]) -> None:
    path = results_dir / "numbers.json"
    path.write_text(json.dumps(numbers, indent=2, default=str) + "\n", encoding="utf-8")
    lines = ["# Headline numbers", ""]

    def walk(prefix: str, value: Any) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                walk(f"{prefix}.{key}" if prefix else str(key), item)
        elif isinstance(value, list):
            if value and not isinstance(value[0], (dict, list)):
                lines.append(f"- {prefix}: {value}")
            elif len(value) <= 6:
                for index, item in enumerate(value):
                    walk(f"{prefix}[{index}]", item)
            else:
                lines.append(f"- {prefix}: {len(value)} rows")
        else:
            lines.append(f"- {prefix}: {value}")

    walk("", numbers)
    (results_dir / "NUMBERS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
