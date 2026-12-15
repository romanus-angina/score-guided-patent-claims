"""Parse a claim into preamble, transition, and ordered elements, then render it back."""

from __future__ import annotations

import re
from dataclasses import dataclass

from patentagent.config import load_config


@dataclass
class ParsedClaim:
    preamble: str
    transition: str
    elements: list[str]
    raw: str

    def render(self) -> str:
        return render_claim(self)


def transitions(config: dict | None = None) -> list[str]:
    cfg = config or load_config()
    return list(cfg["claim"]["transitions"])


def clean_model_claim(text: str) -> str:
    raw = text.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z0-9]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    raw = raw.strip().strip("\"'")
    raw = re.sub(r"(?i)^(?:independent\s+)?claim\s*\d*\s*[:.\-]\s*", "", raw)
    # Models often prefix the only claim with "1. " The period then looks like a second sentence.
    raw = re.sub(r"^\d{1,3}[\.\)]\s+(?=[A-Z])", "", raw)
    raw = raw.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    raw = raw.strip().strip("\"'")
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw


def parse_claim(text: str, config: dict | None = None) -> ParsedClaim:
    raw = clean_model_claim(text)
    phrases = sorted(transitions(config), key=len, reverse=True)
    matches: list[tuple[int, int, str]] = []
    for phrase in phrases:
        pattern = re.compile(rf"\b{re.escape(phrase)}\b", re.IGNORECASE)
        for match in pattern.finditer(raw):
            matches.append((match.start(), match.end(), phrase.lower()))
    if not matches:
        body = raw[:-1].strip() if raw.endswith(".") else raw
        return ParsedClaim(preamble=body, transition="", elements=[], raw=raw)

    # Earliest transition wins. A longer phrase at the same index beats a shorter one.
    matches.sort(key=lambda item: (item[0], -len(item[2])))
    start, end, phrase = matches[0]
    preamble = raw[:start].strip(" \t,;:")
    body = raw[end:].strip()
    body = re.sub(r"^[\s:,\-]+", "", body)
    if body.endswith("."):
        body = body[:-1].strip()
    elements = _split_elements(body)
    return ParsedClaim(preamble=preamble, transition=phrase, elements=elements, raw=raw)


def _split_elements(body: str) -> list[str]:
    if not body:
        return []
    parts = re.split(r"\s*;\s*", body)
    elements: list[str] = []
    for part in parts:
        part = re.sub(r"(?i)^(?:and|or)\s+", "", part).strip(" \t,;")
        part = re.sub(r"\s+", " ", part).strip()
        if part:
            elements.append(part)
    return elements


def render_claim(parsed: ParsedClaim) -> str:
    if not parsed.transition:
        text = parsed.preamble.strip()
        if text and not text.endswith("."):
            text += "."
        return text
    elements = [re.sub(r"\s+", " ", element).strip().rstrip(".") for element in parsed.elements if element.strip()]
    preamble = parsed.preamble.strip().rstrip(":,")
    if not elements:
        text = f"{preamble} {parsed.transition}."
    elif len(elements) == 1:
        text = f"{preamble} {parsed.transition}: {elements[0]}."
    else:
        body = "; ".join(elements[:-1]) + "; and " + elements[-1]
        text = f"{preamble} {parsed.transition}: {body}."
    return re.sub(r"\s+", " ", text).strip()


def canonicalize_claim(text: str, config: dict | None = None) -> str:
    parsed = parse_claim(text, config)
    if not parsed.transition:
        return clean_model_claim(text)
    return parsed.render()
