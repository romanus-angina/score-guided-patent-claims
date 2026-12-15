"""Concurrency sweep for the score-guided loop. Cache is disabled on the measured edits."""

from __future__ import annotations

import asyncio
import shutil
import time
from typing import Any

from patentagent.dkg import dkg_path, extract_dkg
from patentagent.llm import RunContext
from patentagent.loop import ensure_initial, run_condition
from patentagent.storage import write_json


def _copy_setup(source: RunContext, dest: RunContext, patents: list[dict[str, Any]]) -> None:
    for patent in patents:
        patent_id = str(patent["id"])
        src_dkg = dkg_path(source, patent_id)
        dst_dkg = dkg_path(dest, patent_id)
        dst_dkg.parent.mkdir(parents=True, exist_ok=True)
        if src_dkg.exists():
            shutil.copyfile(src_dkg, dst_dkg)
        src_initial = source.run_dir() / "patents" / patent_id / "initial.json"
        dst_initial = dest.run_dir() / "patents" / patent_id / "initial.json"
        if src_initial.exists():
            dst_initial.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_initial, dst_initial)


async def _level(level: int, patents: list[dict[str, Any]], base: RunContext, setup: RunContext) -> dict[str, Any]:
    config = dict(base.config)
    config["llm"] = dict(base.config["llm"])
    config["llm"]["cache_enabled"] = False
    config["loop"] = dict(base.config["loop"])
    config["loop"]["max_iters"] = int(base.config["concurrency"]["iters"])
    config["loop"]["convergence_eps"] = 0.0
    ctx = RunContext(
        run_id=f"{base.config['concurrency']['run_id']}_c{level}",
        config=config,
        root=base.resolved_root(),
    )
    _copy_setup(setup, ctx, patents)

    async def one(patent: dict[str, Any]) -> None:
        async with semaphore:
            await asyncio.to_thread(_one_sync, patent, ctx)

    semaphore = asyncio.Semaphore(level)
    started = time.perf_counter()
    await asyncio.gather(*(one(patent) for patent in patents))
    wall = time.perf_counter() - started
    iterations = len(patents) * int(config["loop"]["max_iters"])
    return {
        "concurrency": level,
        "patents": len(patents),
        "iterations": iterations,
        "wall_s": wall,
        "iterations_per_minute": (iterations / wall * 60.0) if wall else None,
        "n_429": int(ctx.stats.get("n_429", 0)),
        "rate_limit_wait_s": float(ctx.stats.get("rate_limit_wait_s", 0.0)),
    }


def _one_sync(patent: dict[str, Any], ctx: RunContext) -> None:
    from patentagent.dkg import extract_dkg as build
    from patentagent.loop import ensure_initial as initial

    dkg = build(patent, ctx)
    initial_claim = initial(patent, dkg, ctx)
    run_condition(patent, dkg, initial_claim, "score_guided", ctx, stop_eps=0.0)


async def sweep_async(
    patents: list[dict[str, Any]],
    run_ctx: RunContext,
    setup_from: RunContext | None = None,
) -> dict[str, Any]:
    """Score-guided sweep. Scoring uses the process pool only; there is no inline-scoring arm."""
    settings = run_ctx.config["concurrency"]
    chosen = patents[: int(settings["patents"])]
    if len(chosen) < int(settings["patents"]):
        print(f"Only {len(chosen)} patents are available; the config asked for {settings['patents']}.")
    setup = run_ctx.child(run_id=f"{settings['run_id']}_setup")
    if setup_from is not None:
        _copy_setup(setup_from, setup, chosen)
    for patent in chosen:
        if not dkg_path(setup, str(patent["id"])).exists():
            dkg = extract_dkg(patent, setup)
            ensure_initial(patent, dkg, setup)
        elif not (setup.run_dir() / "patents" / str(patent["id"]) / "initial.json").exists():
            from patentagent.storage import read_json

            dkg = read_json(dkg_path(setup, str(patent["id"])))
            ensure_initial(patent, dkg, setup)
    levels = []
    for level in settings["levels"]:
        print(f"Concurrency {level}", flush=True)
        row = await _level(int(level), chosen, run_ctx, setup)
        levels.append(row)
        print(row, flush=True)
    summary = {"levels": levels, "scoring": "process_pool"}
    path = run_ctx.resolved_root() / "runs" / settings["run_id"] / "summary.json"
    write_json(path, summary)
    print(f"Wrote {path}")
    return summary


def sweep(patents: list[dict[str, Any]], run_ctx: RunContext, setup_from: RunContext | None = None) -> dict[str, Any]:
    from patentagent.scoring_pool import pool_workers, start_scoring_pool, stop_scoring_pool

    started_here = pool_workers() == 0
    if started_here:
        start_scoring_pool()
    try:
        return asyncio.run(sweep_async(patents, run_ctx, setup_from=setup_from))
    finally:
        if started_here:
            stop_scoring_pool()
