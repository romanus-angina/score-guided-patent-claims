"""Load config.yaml and resolve the repository root."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def config_path() -> Path:
    return project_root() / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: str | None = None) -> dict[str, Any]:
    target = Path(path) if path else config_path()
    with target.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Config at {target} did not parse to a mapping")
    return data


def reload_config(path: str | None = None) -> dict[str, Any]:
    load_config.cache_clear()
    return load_config(path)
