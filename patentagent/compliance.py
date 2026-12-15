"""Periodic drafting-rule check. Issues become constraints on later edits."""

from __future__ import annotations

import logging
from typing import Any

from patentagent.llm import RunContext, call_llm

logger = logging.getLogger("patentagent.compliance")


def _messages(claim: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You check a patent claim against a short drafting checklist and return only JSON.",
        },
        {
            "role": "user",
            "content": (
                "Check the claim. Return JSON of the form "
                '{"issues": [{"rule": "name", "detail": "what to fix"}]}. '
                "Use an empty list when the claim passes. Rules:\n"
                "1. 35 U.S.C. 112(b) definiteness: the claim must particularly point out and distinctly claim the subject matter.\n"
                "2. Antecedent basis: every 'the' or 'said' noun has an earlier introduction.\n"
                "3. The claim is a single sentence.\n"
                "4. No result-only functional language without supporting structure.\n\n"
                f"Claim:\n{claim}"
            ),
        },
    ]


def coerce_issues(parsed: Any) -> list[dict[str, str]]:
    if isinstance(parsed, dict):
        raw = parsed.get("issues", [])
    elif isinstance(parsed, list):
        raw = parsed
    else:
        raw = []
    issues = []
    for item in raw:
        if isinstance(item, str):
            issues.append({"rule": "unspecified", "detail": item})
        elif isinstance(item, dict):
            issues.append(
                {
                    "rule": str(item.get("rule") or "unspecified"),
                    "detail": str(item.get("detail") or ""),
                }
            )
    return issues


def review_claim(claim: str, run_ctx: RunContext) -> list[dict[str, str]]:
    try:
        result = call_llm(
            "compliance",
            _messages(claim),
            "generator",
            run_ctx,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        logger.warning("Compliance call failed: %s", exc)
        return []
    return coerce_issues(result.parsed)


def constraint_lines(issues: list[dict[str, str]], existing: list[str]) -> list[str]:
    lines = list(existing)
    seen = set(existing)
    for issue in issues:
        line = f"{issue['rule']}: {issue['detail']}".strip()
        if line and line not in seen:
            lines.append(line)
            seen.add(line)
    return lines
