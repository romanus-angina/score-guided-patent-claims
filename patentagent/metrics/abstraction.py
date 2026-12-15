"""Abstraction risk: a sigmoid of functional verbs over structural nouns."""

from __future__ import annotations

import math
from typing import Any

from patentagent.claim import ParsedClaim
from patentagent.localmodels import noun_synsets, parse
from patentagent.metrics.features import iter_entities

_ARTIFACT_CACHE: dict[str, bool] = {}


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    z = math.exp(value)
    return z / (1.0 + z)


def is_artifact(lemma: str, synset_name: str) -> bool:
    key = f"{lemma}|{synset_name}"
    cached = _ARTIFACT_CACHE.get(key)
    if cached is not None:
        return cached
    from nltk.corpus import wordnet as wn

    try:
        target = wn.synset(synset_name)
    except Exception:
        _ARTIFACT_CACHE[key] = False
        return False
    found = False
    for synset in list(noun_synsets(lemma))[:3]:
        if synset == target:
            found = True
            break
        try:
            if target in synset.closure(lambda item: item.hypernyms()):
                found = True
                break
        except Exception:
            continue
    _ARTIFACT_CACHE[key] = found
    return found


def _structural_lemmas(features: dict[str, Any], dkg: dict[str, Any], config: dict[str, Any]) -> set[str]:
    settings = config["metrics"]["abstraction"]
    types = set(settings["structural_types"])
    type_of = {str(node.get("id")): node.get("type", "other") for node in dkg.get("nodes", [])}
    lemmas: set[str] = set()
    for entity in iter_entities(features):
        node_type = type_of.get(str(entity.get("matched_node")))
        structural = node_type in types or is_artifact(entity["lemma"], settings["artifact_synset"])
        if not structural:
            structural = is_artifact(entity["norm"].split()[-1], settings["artifact_synset"])
        if structural:
            lemmas.add(entity["lemma"])
    return lemmas


def _functional_verbs(text: str, structural: set[str], config: dict[str, Any]) -> int:
    settings = config["metrics"]["abstraction"]
    listed = set(settings["functional_verbs"])
    skip = {"comprise", "include", "consist"}
    count = 0
    for token in parse(text):
        if token.pos_ != "VERB" or token.dep_ in {"aux", "auxpass"}:
            continue
        lemma = token.lemma_.lower()
        if lemma in skip:
            continue
        subject = next((child for child in token.children if child.dep_ in {"nsubj", "nsubjpass"}), None)
        nonstructural_subject = False
        if subject is not None:
            subject_lemma = subject.lemma_.lower()
            nonstructural_subject = subject_lemma not in structural and not is_artifact(
                subject_lemma, settings["artifact_synset"]
            )
        if lemma in listed or nonstructural_subject:
            count += 1
    return count


def score_abstraction(
    claim_text: str,
    parsed: ParsedClaim,
    features: dict[str, Any],
    dkg: dict[str, Any],
    config: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    settings = config["metrics"]["abstraction"]
    structural = _structural_lemmas(features, dkg, config)
    verbs = _functional_verbs(claim_text, structural, config)
    ratio = verbs / (len(structural) + 1)
    score = _sigmoid(float(settings["k"]) * (ratio - float(settings["r0"])))
    per_element = []
    for index, element in enumerate(parsed.elements, start=1):
        per_element.append({"index": index, "functional_verbs": _functional_verbs(element, structural, config)})
    return score, {
        "A_r": ratio,
        "A_functional_verbs": verbs,
        "A_structural_nouns": sorted(structural),
        "per_element_abstraction": per_element,
    }
