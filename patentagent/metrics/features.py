"""Element-level features and the on-disk element cache used by E4."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from patentagent.claim import parse_claim
from patentagent.config import project_root
from patentagent.localmodels import encode, get_max_ic, normalize_name, noun_synsets, parse, resnik_ic
from patentagent.storage import read_json, write_json

_TABLE: dict[str, Any] | None = None
_CATEGORY_VECTORS: Any = None


def clip01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


class ElementCache:
    def __init__(self, path: Path | None, namespace: str):
        self.path = path
        self.namespace = namespace
        self.data: dict[str, Any] = {}
        if path is not None and path.exists():
            loaded = read_json(path, {})
            if isinstance(loaded, dict):
                self.data = loaded
        self.hits = 0
        self.misses = 0
        self.time_saved_s = 0.0
        self.dirty = False

    def _key(self, element: str) -> str:
        digest = hashlib.sha256(element.encode("utf-8")).hexdigest()
        return f"{self.namespace}:{digest}"

    def get(self, element: str) -> dict[str, Any] | None:
        item = self.data.get(self._key(element))
        if not item:
            return None
        self.hits += 1
        self.time_saved_s += float(item.get("compute_s") or 0.0)
        return item.get("value")

    def put(self, element: str, value: dict[str, Any], compute_s: float) -> None:
        self.misses += 1
        self.data[self._key(element)] = {"compute_s": compute_s, "value": value}
        self.dirty = True

    def save(self) -> None:
        if self.path is not None and self.dirty:
            write_json(self.path, self.data)
            self.dirty = False

    def snapshot(self) -> tuple[int, int, float]:
        return self.hits, self.misses, self.time_saved_s

    def delta(self, before: tuple[int, int, float]) -> tuple[int, int, float]:
        return (
            self.hits - before[0],
            self.misses - before[1],
            self.time_saved_s - before[2],
        )


def generality(lemma: str, missing: float, unseen_count: float) -> float:
    synsets = noun_synsets(lemma)
    if not synsets:
        return missing
    value = resnik_ic(synsets[0], unseen_count)
    if value is None:
        return missing
    maximum = get_max_ic()
    if maximum <= 0:
        return missing
    return clip01(1.0 - value / maximum)


def _strip_chunk(chunk) -> str:
    tokens = [token.text for token in chunk if token.pos_ != "DET" and token.dep_ != "det"]
    text = " ".join(tokens).strip()
    return text or chunk.root.lemma_


def _modifier_count(doc, deps: set[str]) -> int:
    count = 0
    for token in doc:
        if token.pos_ not in {"NOUN", "PROPN"}:
            continue
        for child in token.children:
            if child.dep_ in deps:
                count += 1
    return count


def load_observability(config: dict[str, Any]) -> list[dict[str, Any]]:
    global _TABLE
    if _TABLE is None:
        path = project_root() / config["metrics"]["detectability"]["table"]
        with path.open(encoding="utf-8") as handle:
            _TABLE = yaml.safe_load(handle)
    return list(_TABLE["categories"])


def category_matrix(config: dict[str, Any]):
    global _CATEGORY_VECTORS
    categories = load_observability(config)
    if _CATEGORY_VECTORS is None or len(_CATEGORY_VECTORS) != len(categories):
        names = [item["id"].replace("_", " ") for item in categories]
        _CATEGORY_VECTORS = encode(names)
    return categories, _CATEGORY_VECTORS


def observability_of(text: str, vector: np.ndarray, config: dict[str, Any]) -> float:
    settings = config["metrics"]["detectability"]
    default = float(settings["default_observability"])
    best: tuple[int, float] | None = None
    lowered = text.lower()
    for category in load_observability(config):
        for keyword in category["keywords"]:
            if re.search(rf"\b{re.escape(str(keyword).lower())}\b", lowered):
                length = len(str(keyword))
                score = float(category["score"])
                if best is None or length > best[0] or (length == best[0] and score > best[1]):
                    best = (length, score)
    if best is not None:
        return best[1]
    categories, matrix = category_matrix(config)
    if matrix.size == 0 or vector.size == 0:
        return default
    sims = matrix @ vector
    index = int(np.argmax(sims))
    if float(sims[index]) >= float(settings["observability_min_similarity"]):
        return float(categories[index]["score"])
    return default


_NODE_VECTORS: dict[tuple[str, ...], np.ndarray] = {}


def _node_vectors(dkg: dict[str, Any]) -> tuple[list[dict[str, Any]], np.ndarray]:
    nodes = [node for node in dkg.get("nodes", []) if node.get("id")]
    if not nodes:
        return [], np.zeros((0, 0))
    key = tuple(str(node["id"]) for node in nodes)
    cached = _NODE_VECTORS.get(key)
    if cached is not None and len(cached) == len(nodes):
        return nodes, cached
    vectors = encode(list(key))
    _NODE_VECTORS[key] = vectors
    return nodes, vectors


def _match(norm: str, lemma: str, vector: np.ndarray, nodes: list[dict], vectors: np.ndarray, threshold: float):
    for node in nodes:
        node_id = str(node["id"])
        if norm == node_id or lemma == node_id:
            return node_id, 1.0
    if not nodes or vector.size == 0 or vectors.size == 0:
        return None, 0.0
    sims = vectors @ vector
    index = int(np.argmax(sims))
    similarity = float(sims[index])
    if similarity >= threshold:
        return str(nodes[index]["id"]), similarity
    return None, similarity


def _element_record(element: str, dkg: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    breadth = config["metrics"]["breadth"]
    doc = parse(element)
    noun_tokens = []
    for token in doc:
        if token.pos_ not in {"NOUN", "PROPN"}:
            continue
        lemma = token.lemma_.lower()
        noun_tokens.append(
            {
                "lemma": lemma,
                "generality": generality(
                    lemma,
                    float(breadth["missing_synset_generality"]),
                    float(breadth["missing_in_brown_count"]),
                ),
            }
        )
    raw_entities = []
    for chunk in doc.noun_chunks:
        surface = _strip_chunk(chunk)
        norm = normalize_name(surface)
        if not norm:
            continue
        raw_entities.append(
            {
                "text": surface,
                "lemma": chunk.root.lemma_.lower(),
                "norm": norm,
            }
        )
    vectors = encode([item["text"] for item in raw_entities]) if raw_entities else np.zeros((0, 0))
    nodes, node_vecs = _node_vectors(dkg)
    threshold = float(config["metrics"]["novelty"]["node_match_threshold"])
    entities = []
    for index, item in enumerate(raw_entities):
        vector = vectors[index] if len(vectors) else np.zeros((0,))
        matched, similarity = _match(item["norm"], item["lemma"], vector, nodes, node_vecs, threshold)
        entities.append(
            {
                **item,
                "embedding": [round(float(value), 6) for value in vector],
                "observability": observability_of(f"{item['text']} {item['lemma']}", vector, config),
                "matched_node": matched,
                "match_similarity": similarity,
            }
        )
    return {
        "noun_tokens": noun_tokens,
        "noun_token_count": len(noun_tokens),
        "modifier_count": _modifier_count(doc, set(breadth["modifier_deps"])),
        "entities": entities,
    }


def build_features(claim_text: str, dkg: dict[str, Any], config: dict[str, Any], cache: ElementCache) -> dict[str, Any]:
    import time

    parsed = parse_claim(claim_text, config)
    elements = []
    for element in parsed.elements:
        cached = cache.get(element)
        if cached is not None:
            elements.append(cached)
            continue
        started = time.perf_counter()
        record = _element_record(element, dkg, config)
        cache.put(element, record, time.perf_counter() - started)
        elements.append(record)
    return {"elements": elements, "parsed": parsed, "text": claim_text}


def iter_entities(features: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for element in features["elements"]:
        rows.extend(element["entities"])
    return rows


def as_vector(entity: dict[str, Any]) -> np.ndarray:
    return np.asarray(entity.get("embedding") or [], dtype=float)
