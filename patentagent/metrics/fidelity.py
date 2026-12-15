"""Fidelity: fraction of drafting-rule checks that pass."""

from __future__ import annotations

import re
from typing import Any

from patentagent.claim import ParsedClaim
from patentagent.localmodels import noun_synsets, parse


def _rightmost_noun_lemma(chunk) -> str:
    nouns = [token for token in chunk if token.pos_ in {"NOUN", "PROPN"}]
    token = nouns[-1] if nouns else chunk.root
    return token.lemma_.lower()


def _role(chunk, introducers: list[str], referencers: list[str]) -> tuple[str, str]:
    text = chunk.text.lower().strip()
    lemma = _rightmost_noun_lemma(chunk)
    for prefix in sorted(referencers, key=len, reverse=True):
        if text == prefix or text.startswith(prefix + " "):
            return "ref", lemma
    for prefix in sorted(introducers, key=len, reverse=True):
        if text == prefix or text.startswith(prefix + " "):
            return "intro", lemma
    return "bare", lemma


def _mentions(parsed: ParsedClaim, config: dict[str, Any]) -> list[tuple[int, str, str]]:
    settings = config["metrics"]["fidelity"]
    rows: list[tuple[int, str, str]] = []
    pieces = [parsed.preamble, *parsed.elements]
    for offset, text in enumerate(pieces):
        if not text.strip():
            continue
        doc = parse(text)
        for chunk in doc.noun_chunks:
            role, lemma = _role(chunk, list(settings["introducers"]), list(settings["referencers"]))
            rows.append((offset - 1, role, lemma))
    return rows


def _synonyms(left: str, right: str) -> bool:
    if left == right:
        return False
    left_sets = set(noun_synsets(left))
    right_sets = set(noun_synsets(right))
    if not left_sets or not right_sets:
        return False
    if left_sets & right_sets:
        return True
    names = {lemma.name().lower() for synset in left_sets for lemma in synset.lemmas()}
    return right.replace(" ", "_") in names


def _single_sentence(text: str) -> bool:
    stripped = text.strip()
    if not stripped.endswith("."):
        return False
    core = re.sub(r"\b(?:Fig|Figs|e\.g|i\.e|U\.S|No|Dr|Inc|Corp)\.", "", stripped, flags=re.IGNORECASE)
    core = re.sub(r"\d+\.\d+", "", core)
    return core[:-1].count(".") == 0


def score_fidelity(claim_text: str, parsed: ParsedClaim, config: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    mentions = _mentions(parsed, config)
    introduced: set[str] = set()
    first_intro: dict[str, int] = {}
    antecedent = True
    order_ok = True
    for element_index, role, lemma in mentions:
        if role == "ref":
            if lemma not in introduced:
                antecedent = False
            intro_at = first_intro.get(lemma)
            if element_index >= 0 and intro_at is not None and intro_at > element_index:
                order_ok = False
        if role == "intro":
            introduced.add(lemma)
            first_intro.setdefault(lemma, element_index)
    lemmas = []
    for _, _, lemma in mentions:
        if lemma not in lemmas:
            lemmas.append(lemma)
    consistent = True
    for index, left in enumerate(lemmas):
        for right in lemmas[index + 1 :]:
            if _synonyms(left, right):
                consistent = False
                break
        if not consistent:
            break
    allowed = set(config["claim"]["transitions"])
    checks = {
        "preamble": bool(parsed.preamble.strip()),
        "transition": parsed.transition in allowed,
        "has_element": bool(parsed.elements),
        "antecedent_basis": antecedent,
        "consistent_terminology": consistent,
        "single_sentence": _single_sentence(parsed.raw or claim_text),
        "element_order": order_ok,
    }
    names = list(config["metrics"]["fidelity"]["checks"])
    flags = [bool(checks[name]) for name in names]
    score = float(sum(flags) / len(flags)) if flags else 0.0
    return score, {"F_checks": {name: bool(checks[name]) for name in names}, "F_failed": [name for name in names if not checks[name]]}
