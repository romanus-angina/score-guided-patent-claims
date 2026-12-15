"""Process-pool claim scoring. Each worker loads the local models once."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

_POOL: ProcessPoolExecutor | None = None
_WORKERS = 0


class ScoreContext:
    """Picklable stand-in for RunContext. Workers use it only for local logs and the element cache."""

    def __init__(
        self,
        run_id: str,
        patent_id: str | None,
        condition: str | None,
        iteration: int | None,
        root: str,
        config: dict[str, Any],
    ):
        self.run_id = run_id
        self.patent_id = patent_id
        self.condition = condition
        self.iteration = iteration
        self.root = root
        self.config = config

    def resolved_root(self) -> Path:
        return Path(self.root)

    def run_dir(self) -> Path:
        return Path(self.root) / "runs" / self.run_id


def _warm(_index: int) -> int:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"] = "1"
    from patentagent.localmodels import get_embedder, get_ic, get_nlp

    get_nlp()
    get_embedder()
    get_ic()
    return _index


def _score_job(payload: dict[str, Any]) -> dict[str, Any]:
    from patentagent.metrics import score_claim

    ctx = ScoreContext(
        run_id=payload["run_id"],
        patent_id=payload["patent_id"],
        condition=payload["condition"],
        iteration=payload["iteration"],
        root=payload["root"],
        config=payload["config"],
    )
    result = score_claim(
        payload["claim"],
        payload["dkg"],
        payload["initial"],
        run_ctx=ctx,
        is_initial=bool(payload["is_initial"]),
        config=payload["config"],
    )
    result.pop("parsed_claim", None)
    return _plain(result)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:
            return value
    return value


def pool_workers() -> int:
    return _WORKERS


def start_scoring_pool(workers: int | None = None) -> int:
    """Start one worker per core and block until each worker has loaded its models."""
    global _POOL, _WORKERS
    if _POOL is not None:
        return _WORKERS
    count = workers if workers and workers > 0 else (os.cpu_count() or 1)
    _POOL = ProcessPoolExecutor(max_workers=count)
    futures = [_POOL.submit(_warm, index) for index in range(count)]
    for future in futures:
        future.result()
    _WORKERS = count
    return count


def stop_scoring_pool() -> None:
    global _POOL, _WORKERS
    if _POOL is not None:
        _POOL.shutdown(wait=True, cancel_futures=False)
    _POOL = None
    _WORKERS = 0


def score_if_pooled(claim: str, dkg: dict[str, Any], initial: str, run_ctx: Any, is_initial: bool) -> dict[str, Any]:
    from patentagent.metrics import score_claim

    if _POOL is None:
        result = score_claim(claim, dkg, initial, run_ctx=run_ctx, is_initial=is_initial, config=run_ctx.config)
        result.pop("parsed_claim", None)
        return result
    payload = {
        "claim": claim,
        "dkg": dkg,
        "initial": initial,
        "is_initial": is_initial,
        "config": run_ctx.config,
        "run_id": run_ctx.run_id,
        "patent_id": run_ctx.patent_id,
        "condition": run_ctx.condition,
        "iteration": run_ctx.iteration,
        "root": str(run_ctx.resolved_root()),
    }
    return _POOL.submit(_score_job, payload).result()
