"""Local models shared by the DKG and the six metrics. Loaded once per process."""

from __future__ import annotations

import os
import re
import threading
from functools import lru_cache
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_LOCK = threading.Lock()
_NLP: Any = None
_EMBEDDER: Any = None
_IC: Any = None
_MAX_IC: float | None = None


def _cfg() -> dict[str, Any]:
    from patentagent.config import load_config

    return load_config()


def ensure_nltk() -> None:
    import nltk

    targets = {
        "wordnet": "corpora/wordnet",
        "omw-1.4": "corpora/omw-1.4",
        "wordnet_ic": "corpora/wordnet_ic",
    }
    for package, resource in targets.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)


def get_nlp():
    global _NLP
    if _NLP is None:
        import spacy

        name = _cfg()["embedding"]["spacy_model"]
        try:
            _NLP = spacy.load(name)
        except OSError as exc:
            raise RuntimeError(
                f"spaCy model {name} is not installed. Run: python -m spacy download {name}"
            ) from exc
    return _NLP


def get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        name = _cfg()["embedding"]["model"]
        _EMBEDDER = SentenceTransformer(name, device="cpu")
    return _EMBEDDER


def get_ic():
    global _IC
    if _IC is None:
        ensure_nltk()
        from nltk.corpus import wordnet_ic

        _IC = wordnet_ic.ic("ic-brown.dat")
    return _IC


def resnik_ic(synset, unseen_count: float) -> float | None:
    """Resnik information content from the Brown IC table.

    Current NLTK builds do not expose ``Synset.information_content``.
    """
    import math

    table = get_ic()[synset.pos()]
    total = float(table[0])
    if total <= 0:
        return None
    freq = float(table.get(synset.offset(), 0) or 0)
    if freq <= 0:
        freq = float(unseen_count)
    if freq <= 0:
        return None
    return -math.log(freq / total)


def get_max_ic() -> float:
    """Maximum Brown-corpus Resnik IC over noun offsets present in the table."""
    global _MAX_IC
    if _MAX_IC is None:
        import math

        table = get_ic()["n"]
        total = float(table[0])
        maximum = 0.0
        for offset, freq in table.items():
            if offset == 0 or not freq or total <= 0:
                continue
            value = -math.log(float(freq) / total)
            if value > maximum:
                maximum = value
        _MAX_IC = maximum or 1.0
    return _MAX_IC


@lru_cache(maxsize=20000)
def noun_synsets(lemma: str):
    from nltk.corpus import wordnet as wn

    ensure_nltk()
    key = lemma.lower().replace(" ", "_")
    found = wn.synsets(key, pos=wn.NOUN)
    if found:
        return tuple(found)
    if "_" in key:
        return tuple(wn.synsets(key.split("_")[-1], pos=wn.NOUN))
    return tuple()


def normalize_name(name: str) -> str:
    text = re.sub(r"[^a-z0-9 \-]", " ", str(name).lower())
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    with _LOCK:
        doc = get_nlp()(text)
    head_index = None
    chunks = list(doc.noun_chunks)
    if chunks:
        head_index = chunks[0].root.i
    else:
        nouns = [token for token in doc if token.pos_ in {"NOUN", "PROPN"}]
        if nouns:
            head_index = nouns[-1].i
    pieces: list[str] = []
    for token in doc:
        if token.is_space or token.is_punct:
            continue
        if head_index is not None and token.i == head_index:
            pieces.append(token.lemma_.lower())
        else:
            pieces.append(token.text.lower())
    return re.sub(r"\s+", " ", " ".join(pieces)).strip()


def encode(texts: list[str]):
    import numpy as np

    if not texts:
        return np.zeros((0, 0))
    batch = int(_cfg()["embedding"]["batch_size"])
    with _LOCK:
        vectors = get_embedder().encode(
            list(texts),
            batch_size=batch,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
    return np.asarray(vectors)


def parse(text: str):
    with _LOCK:
        return get_nlp()(text)
