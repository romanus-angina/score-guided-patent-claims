"""Tiktoken helpers. The encoding name comes from config."""

from __future__ import annotations

from functools import lru_cache

import tiktoken


@lru_cache(maxsize=4)
def _encoding(name: str):
    return tiktoken.get_encoding(name)


def count_tokens(text: str, encoding: str) -> int:
    if not text:
        return 0
    return len(_encoding(encoding).encode(text))


def truncate_tokens(text: str, max_tokens: int, encoding: str) -> str:
    if max_tokens <= 0 or not text:
        return ""
    enc = _encoding(encoding)
    ids = enc.encode(text)
    if len(ids) <= max_tokens:
        return text
    return enc.decode(ids[:max_tokens])


def count_messages(messages: list[dict], encoding: str, overhead_per_message: int) -> int:
    total = 0
    for message in messages:
        total += int(overhead_per_message)
        content = message.get("content") or ""
        if not isinstance(content, str):
            content = str(content)
        total += count_tokens(content, encoding)
    return total
