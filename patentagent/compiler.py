"""Turn an optimization priority vector into one incremental edit prompt."""

from __future__ import annotations

from typing import Any

from patentagent.llm import timed


def _novelty_lines(dkg: dict[str, Any]) -> str:
    nodes = dkg.get("novelty_nodes") or []
    edges = dkg.get("novelty_edges") or []
    lines = [f"- {node}" for node in nodes] or ["- (none)"]
    for edge in edges:
        lines.append(f"- {edge['source']} {edge['relation']} {edge['target']}")
    return "\n".join(lines)


def _element_index(components: dict[str, Any], kind: str) -> int:
    rows = components.get("per_element") or []
    if not rows:
        return 1
    if kind == "breadth":
        return min(rows, key=lambda row: (row["generality"], row["index"]))["index"]
    if kind == "detectability":
        return min(rows, key=lambda row: (row["observability"], row["index"]))["index"]
    abstract = components.get("per_element_abstraction") or []
    if kind == "abstraction" and abstract:
        return max(abstract, key=lambda row: (row["functional_verbs"], -row["index"]))["index"]
    return int(rows[0]["index"])


def _instructions(priority: dict[str, Any], components: dict[str, Any], dkg: dict[str, Any]) -> list[str]:
    labels = priority["labels"]
    missing = [
        node
        for node in dkg.get("novelty_nodes", [])
        if node not in set(components.get("N_claim_nodes") or [])
    ]
    present = components.get("N_intersection") or []
    failed = ", ".join(components.get("F_failed") or []) or "none"
    breadth_i = _element_index(components, "breadth")
    detect_i = _element_index(components, "detectability")
    abstract_i = _element_index(components, "abstraction")
    library = {
        "B": {
            "IMPROVE": (
                f"Replace limiting operators (only, exactly, must, a single) in element {breadth_i} "
                "with broadening operators (one or more, configured to, comprising) only where the description supports it."
            ),
            "PRESERVE": "Do not narrow breadth. Keep existing general terms. Do not add only, exactly, must, or a single.",
        },
        "N": {
            "IMPROVE": "Reintroduce these novelty-bearing entities if the claim dropped them: "
            + (", ".join(missing) if missing else "(all novelty entities are already present)")
            + ". Do not add entities outside the disclosure.",
            "PRESERVE": "Keep every novelty-bearing entity already in the claim: "
            + (", ".join(present) if present else "(none yet)"),
        },
        "D": {
            "IMPROVE": (
                f"In element {detect_i}, prefer a concrete, externally observable structure "
                "(a device, signal, material, or measurable output) over an abstract label, where the description supports it."
            ),
            "PRESERVE": "Do not replace an observable element with a more abstract one.",
        },
        "F": {
            "IMPROVE": (
                f"Fix these drafting defects: {failed}. Keep a preamble, one transitional phrase, "
                "antecedent basis for every 'the' or 'said' noun, one consistent head noun per entity, "
                "and a single sentence."
            ),
            "PRESERVE": "Do not introduce antecedent-basis errors, extra sentences, or a second name for an entity.",
        },
        "A": {
            "IMPROVE": (
                f"In element {abstract_i}, replace result-only verbs with the structural object that performs "
                "or contains the function, where the description supports that object."
            ),
            "PRESERVE": "Do not add functional language such as configured to determine, compute, optimize, or manage.",
        },
        "K": {
            "IMPROVE": "Shorten the claim. Remove wherein, whereby, and such-that clauses that are not required for antecedent basis.",
            "PRESERVE": "Do not add wherein, whereby, or such-that clauses, and do not lengthen an element.",
        },
    }
    lines = []
    for metric, label in labels.items():
        if label == "HOLD":
            continue
        lines.append(f"[{label} {metric}] {library[metric][label]}")
    return lines


def _recent_block(recent_attempts: list[str] | None) -> str:
    body = "\n".join(f"- {line}" for line in recent_attempts) if recent_attempts else "- (none)"
    return "\n\nRecent edit attempts:\n" + body


def compile_edit(
    patent: dict[str, Any],
    claim: str,
    dkg: dict[str, Any],
    priority: dict[str, Any],
    components: dict[str, Any],
    constraints: list[str],
    run_ctx,
    recent_attempts: list[str] | None = None,
) -> list[dict[str, str]]:
    with timed("compile", run_ctx):
        edits = _instructions(priority, components, dkg)
        constraint_text = "\n".join(f"- {item}" for item in constraints) or "- (none)"
        content = (
            "Make a small incremental edit to the patent claim. "
            "Return the full edited claim only. "
            "Do not add elements not supported by the description. "
            "Keep the claim as one sentence.\n\n"
            "Edit instructions:\n"
            + ("\n".join(edits) if edits else "- Make no substantive change.")
            + "\n\nCompliance constraints:\n"
            + constraint_text
            + _recent_block(recent_attempts)
            + "\n\nNovelty-bearing disclosure entities:\n"
            + _novelty_lines(dkg)
            + f"\n\nTitle: {patent.get('title', '')}\n"
            + f"Summary: {patent.get('summary', '')}\n"
            + f"Description: {patent.get('description', '')}\n\n"
            + f"Current claim:\n{claim}"
        )
        return [
            {
                "role": "system",
                "content": "You edit United States patent claims. Follow the instructions exactly and return only the claim.",
            },
            {"role": "user", "content": content},
        ]


def initial_messages(patent: dict[str, Any], dkg: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "You draft one United States patent claim. Return only the claim.",
        },
        {
            "role": "user",
            "content": (
                "Draft one independent claim for the invention. Center it on the novelty-bearing entities below. "
                "Use a preamble, the transitional phrase comprising, and elements separated by semicolons. "
                "Every element must be supported by the description. Return only the claim.\n\n"
                "Novelty-bearing disclosure entities:\n"
                + _novelty_lines(dkg)
                + f"\n\nTitle: {patent.get('title', '')}\n"
                + f"Summary: {patent.get('summary', '')}\n"
                + f"Description: {patent.get('description', '')}"
            ),
        },
    ]


def naive_messages(
    patent: dict[str, Any],
    claim: str,
    constraints: list[str],
    recent_attempts: list[str] | None = None,
) -> list[dict[str, str]]:
    constraint_text = "\n".join(f"- {item}" for item in constraints) or "- (none)"
    return [
        {
            "role": "system",
            "content": "You edit United States patent claims. Return only the claim.",
        },
        {
            "role": "user",
            "content": (
                "Improve this patent claim. Keep it as one sentence. "
                "Do not add elements that are not supported by the description. "
                "Return only the full edited claim.\n\n"
                "Compliance constraints:\n"
                + constraint_text
                + _recent_block(recent_attempts)
                + f"\n\nTitle: {patent.get('title', '')}\n"
                + f"Summary: {patent.get('summary', '')}\n"
                + f"Description: {patent.get('description', '')}\n\n"
                + f"Claim:\n{claim}"
            ),
        },
    ]
