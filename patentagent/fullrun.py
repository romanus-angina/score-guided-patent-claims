"""One-hour full run: preflight, concurrent main queue, then judge and the sweep together."""

from __future__ import annotations

import asyncio
import shutil
import time
from pathlib import Path
from typing import Any

from patentagent.concurrency import sweep_async
from patentagent.data import load_patents
from patentagent.dkg import dkg_path
from patentagent.judge import judge_run_async
from patentagent.llm import RunContext
from patentagent.loop import execute, execute_concurrent
from patentagent.review_export import export_review
from patentagent.schedule import interleave_by_domain
from patentagent.scoring_pool import start_scoring_pool, stop_scoring_pool
from patentagent.storage import read_json, write_json


def _phase(name: str, started: float) -> float:
    elapsed = time.perf_counter() - started
    print(f"Phase {name} elapsed {elapsed:.1f}s ({elapsed / 60:.1f} min)", flush=True)
    return elapsed


def _copy_tree(src: Path, dest: Path) -> None:
    if not src.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def _reuse_setup(src: RunContext, dest: RunContext, patent_id: str) -> None:
    _copy_tree(dkg_path(src, patent_id), dkg_path(dest, patent_id))
    _copy_tree(
        src.run_dir() / "patents" / patent_id / "initial.json",
        dest.run_dir() / "patents" / patent_id / "initial.json",
    )


def _note(ctx: RunContext, fields: dict[str, Any]) -> None:
    path = ctx.run_dir() / "metadata.json"
    current = read_json(path, {})
    if not isinstance(current, dict):
        current = {}
    current.update(fields)
    write_json(path, current)


async def _pipeline(patents: list[dict[str, Any]], config: dict[str, Any], root: Path, workers: int) -> None:
    settings = config["full_run"]
    domains = list(config["data"]["domains"])
    ordered = interleave_by_domain(patents, domains)
    phases: dict[str, float] = {}

    pipeline_started = time.perf_counter()
    pre_iters = int(settings["preflight_iters"])
    pre_config = _with_iters(config, pre_iters)
    pre_ctx = RunContext(run_id=str(settings["preflight_run_id"]), config=pre_config, root=root)
    reused = _reuse_prior(root, settings.get("reuse_run_id"), pre_ctx, ordered)
    if reused:
        print(f"Reused {reused} disclosure graphs and initial claims from {settings.get('reuse_run_id')}", flush=True)
    started = time.perf_counter()
    print(
        f"Preflight: patent {ordered[0]['id']} ({ordered[0].get('domain')}), "
        f"{pre_iters} iterations, concurrency 1",
        flush=True,
    )
    await asyncio.to_thread(execute, [ordered[0]], pre_ctx, "all")
    preflight_s = _phase("preflight", started)
    phases["preflight"] = preflight_s
    seconds_per_iteration = preflight_s / pre_iters
    concurrency = int(settings["concurrency"])
    max_iters = int(settings["max_iters"])
    projected = (len(ordered) / concurrency) * seconds_per_iteration * max_iters
    print(
        f"Seconds per iteration: {seconds_per_iteration:.1f}",
        flush=True,
    )
    print(
        f"Projected main-run wall time at max_iters={max_iters}, "
        f"concurrency={concurrency}, {len(ordered)} patents: {projected / 60:.1f} min",
        flush=True,
    )
    cap_s = float(settings["projection_cap_minutes"]) * 60.0
    if projected > cap_s:
        max_iters = int(settings["fallback_iters"])
        projected = (len(ordered) / concurrency) * seconds_per_iteration * max_iters
        print(
            f"Projection is over {settings['projection_cap_minutes']:.0f} minutes. "
            f"max_iters set to {max_iters}.",
            flush=True,
        )
        print(f"Revised projected main-run wall time: {projected / 60:.1f} min", flush=True)

    main_config = _with_iters(config, max_iters)
    ctx = RunContext(run_id=str(settings["run_id"]), config=main_config, root=root)
    _reuse_prior(root, settings.get("reuse_run_id"), ctx, ordered)
    _reuse_setup(pre_ctx, ctx, str(ordered[0]["id"]))
    _note(
        ctx,
        {
            "concurrency": concurrency,
            "max_iters": max_iters,
            "score_workers": workers,
            "seconds_per_iteration": seconds_per_iteration,
            "projected_main_s": projected,
            "queue": [str(patent["id"]) for patent in ordered],
            "queue_order": "interleaved_by_domain",
        },
    )
    write_json(ctx.run_dir() / "queue.json", [{"id": str(patent["id"]), "domain": patent.get("domain")} for patent in ordered])
    started = time.perf_counter()
    print(
        f"Main run: {len(ordered)} patents, max_iters={max_iters}, concurrency={concurrency}, "
        f"score workers={workers}",
        flush=True,
    )
    await execute_concurrent(ordered, ctx, "all", concurrency)
    phases["main"] = _phase("main", started)

    async def _timed(name: str, coro: Any) -> None:
        began = time.perf_counter()
        await coro
        phases[name] = _phase(name, began)

    finished = [
        patent
        for patent in ordered
        if _finished(ctx, str(patent["id"]), "score_guided")
    ]
    sweep_summary = root / "runs" / "concurrency" / "summary.json"
    tasks = [_timed("judge", judge_run_async(finished, ctx))]
    if sweep_summary.exists():
        print("Keeping the existing concurrency sweep.", flush=True)
        phases["concurrency_sweep"] = 0.0
    else:
        sweep_patents = finished[: int(config["concurrency"]["patents"])]
        tasks.append(_timed("concurrency_sweep", sweep_async(sweep_patents, ctx, setup_from=ctx)))
    outcomes = await asyncio.gather(*tasks, return_exceptions=True)
    errors = [outcome for outcome in outcomes if isinstance(outcome, Exception)]
    for error in errors:
        print(f"Phase failed: {error}", flush=True)
    if errors:
        raise errors[0]
    started = time.perf_counter()
    export_review(finished, ctx)
    phases["manual_review"] = _phase("manual_review", started)
    phases["wall_clock"] = time.perf_counter() - pipeline_started
    print(
        f"Pipeline wall clock {phases['wall_clock']:.1f}s ({phases['wall_clock'] / 60:.1f} min)",
        flush=True,
    )
    write_json(ctx.run_dir() / "phases.json", phases)
    _write_run_facts(root, ctx, ordered, phases)
    from patentagent.analysis import run_all

    run_all(ctx.run_dir(), root / "results", config, root)


def _reuse_prior(root: Path, source_id: Any, dest: RunContext, patents: list[dict[str, Any]]) -> int:
    if not source_id:
        return 0
    source = RunContext(run_id=str(source_id), config=dest.config, root=root)
    copied = 0
    for patent in patents:
        patent_id = str(patent["id"])
        src_dkg = dkg_path(source, patent_id)
        graph = read_json(src_dkg, None)
        if not isinstance(graph, dict) or not graph.get("nodes"):
            continue
        _reuse_setup(source, dest, patent_id)
        copied += 1
    return copied


def _write_run_facts(root: Path, ctx: RunContext, ordered: list[dict[str, Any]], phases: dict[str, float]) -> None:
    from collections import Counter

    finished = [patent for patent in ordered if _finished(ctx, str(patent["id"]), "score_guided")]
    counts = Counter(str(patent.get("domain")) for patent in finished)
    missed = [patent for patent in ordered if patent not in finished]
    lines = [
        "# Run facts outside the analysis tables",
        "",
        "`NUMBERS.md` and `numbers.json` are the statistical source. These wall-clock facts are not in those files.",
        "",
        f"- Run id: {ctx.run_id}. Iterations: {ctx.config['loop']['max_iters']}. Concurrency: {ctx.config['full_run']['concurrency']}.",
        f"- Preflight elapsed {phases.get('preflight', 0):.1f}s.",
        f"- Main run elapsed {phases.get('main', 0) / 60:.1f} min.",
        f"- Judge elapsed {phases.get('judge', 0) / 60:.1f} min. The concurrency sweep from the earlier run was kept.",
        f"- Pipeline wall clock {phases.get('wall_clock', 0) / 60:.1f} min. This does not double-count the overlapping judge and sweep.",
        f"- Finished patents: {len(finished)}. " + ", ".join(f"{domain} {counts[domain]}" for domain in counts) + ".",
    ]
    if missed:
        lines.append(
            "- Unfinished patents: " + ", ".join(f"{patent['id']} ({patent.get('domain')})" for patent in missed) + "."
        )
    lines.extend(
        [
            "- The judged score-guided claim is the best-U claim. There is no final-versus-best-U judge pair. Coverage compares each condition with filed Claim 1.",
            "- Manual rank columns are empty. Do not report human agreement.",
            "- Disclosure graphs and initial claims were copied from the earlier 20-iteration run when they already existed.",
            "",
        ]
    )
    path = root / "results" / "RUN_FACTS.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {path}", flush=True)


def _with_iters(config: dict[str, Any], iters: int) -> dict[str, Any]:
    import copy

    updated = copy.deepcopy(config)
    updated["loop"] = dict(updated["loop"])
    updated["loop"]["max_iters"] = iters
    updated["loop"]["convergence_eps"] = 0.0
    return updated


def _finished(ctx: RunContext, patent_id: str, condition: str) -> bool:
    path = ctx.run_dir() / "patents" / patent_id / f"{condition}.json"
    state = read_json(path, {})
    return bool(isinstance(state, dict) and state.get("finished"))


def run_full(config: dict[str, Any], root: Path) -> None:
    patents = load_patents(root)
    if not patents:
        raise RuntimeError("No patents in data/processed. Run prepare-data first.")
    print(f"Loading scoring workers (one per core)...", flush=True)
    warm = time.perf_counter()
    workers = start_scoring_pool(int(config["full_run"].get("score_workers") or 0) or None)
    print(f"Scoring pool ready: {workers} workers in {time.perf_counter() - warm:.1f}s", flush=True)
    try:
        asyncio.run(_pipeline(patents, config, root, workers))
    finally:
        stop_scoring_pool()
