"""Command line entry points."""

from __future__ import annotations

import copy
import logging
import os
from pathlib import Path

import typer
from dotenv import load_dotenv

from patentagent.config import load_config, project_root
from patentagent.estimate import format_plan, plan_cost
from patentagent.llm import BudgetExceeded, RunContext

app = typer.Typer(add_completion=False, no_args_is_help=True)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
for noisy in ("httpx", "httpcore", "litellm", "openai", "anthropic", "urllib3", "datasets", "filelock"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


def _root() -> Path:
    return project_root()


def _load_env() -> None:
    load_dotenv(_root() / ".env")


def _config() -> dict:
    return copy.deepcopy(load_config())


def _require(role: str) -> None:
    _load_env()
    needed = "ANTHROPIC_API_KEY" if role == "judge" else "OPENAI_API_KEY"
    if not os.environ.get(needed):
        raise typer.BadParameter(f"Missing {needed} in .env. No request was sent.")


def _patents(spec: str):
    from patentagent.data import load_patents, select_patents

    return select_patents(load_patents(_root()), spec)


def _ctx(run_id: str, config: dict | None = None) -> RunContext:
    return RunContext(run_id=run_id, config=config or _config(), root=_root())


def _smoke_patents(patents: list[dict]) -> list[dict]:
    chosen = []
    seen = set()
    for patent in patents:
        if patent["domain"] in seen:
            continue
        chosen.append(patent)
        seen.add(patent["domain"])
    return chosen


def _print_cost(run_id: str) -> None:
    from patentagent.storage import read_jsonl

    rows = read_jsonl(_root() / "runs" / run_id / "calls.jsonl")
    spent: dict[str, float] = {}
    for row in rows:
        if row.get("cache_hit") or row.get("error"):
            continue
        model = str(row.get("model") or "")
        provider = model.split("/", 1)[0] if model else "unknown"
        spent[provider] = spent.get(provider, 0.0) + float(row.get("cost_usd") or 0.0)
    print("Measured cost for this run (cache hits excluded):")
    for provider, amount in sorted(spent.items()):
        print(f"  {provider}: ${amount:.4f}")
    print(f"  total: ${sum(spent.values()):.4f}")


def _noop_count(state: dict) -> int:
    total = 0
    for row in state.get("iterations") or []:
        attempts = row.get("attempts") or []
        if attempts:
            total += sum(1 for item in attempts if item.get("noop"))
        elif row.get("noop"):
            total += 1
    return total


def _print_trajectory(run_id: str) -> None:
    from patentagent.storage import read_json

    folder = _root() / "runs" / run_id / "patents"
    paths = sorted(folder.glob("*/score_guided.json"))
    if not paths:
        print("No score_guided trajectory was written.")
        return
    for path in paths:
        state = read_json(path)
        print(f"Trajectory {state.get('patent_id')} ({state.get('domain')})")
        print(f"{'iter':>4} {'U':>7} {'B':>7} {'N':>7} {'D':>7} {'F':>7} {'A':>7} {'K':>7}")
        for row in state.get("iterations") or []:
            scores = row["scores"]
            print(
                f"{row['iteration']:4d} {scores['U']:7.3f} {scores['B']:7.3f} {scores['N']:7.3f} "
                f"{scores['D']:7.3f} {scores['F']:7.3f} {scores['A']:7.3f} {scores['K']:7.3f}"
            )
        print(f"best U {state.get('best_u')} at iteration {state.get('best_iteration')}")
        patent_dir = path.parent
        for condition in ("naive", "score_guided"):
            condition_path = patent_dir / f"{condition}.json"
            if condition_path.exists():
                print(f"  noop {condition}: {_noop_count(read_json(condition_path))}")


@app.command("estimate-cost")
def estimate_cost() -> None:
    """Dry run: expected calls, tokens, and USD. No API calls."""
    config = _config()
    print("Full plan")
    print(format_plan(plan_cost(config)))
    print()
    print("Smoke plan")
    domains = len(config["data"]["domains"])
    print(format_plan(plan_cost(config, n_patents=domains, iters=int(config["smoke"]["iterations"]))))


@app.command("prepare-data")
def prepare_data(force: bool = typer.Option(False, "--force")) -> None:
    """Download and filter HUPD into the processed input files."""
    from patentagent.data import prepare_data as build

    build(_config(), _root(), force=force)


@app.command("build-dkg")
def build_dkg(
    run_id: str = typer.Option("main", "--run-id"),
    patents: str = typer.Option("all", "--patents"),
) -> None:
    """Extract one disclosure graph per selected patent."""
    from patentagent.dkg import extract_dkg

    _require("generator")
    ctx = _ctx(run_id)
    selected = _patents(patents)
    for index, patent in enumerate(selected, start=1):
        print(f"[dkg {index}/{len(selected)}] {patent['id']}")
        try:
            extract_dkg(patent, ctx)
        except BudgetExceeded as exc:
            _abort(ctx, exc)
            raise typer.Exit(code=2) from exc


@app.command("dkg-inspect")
def dkg_inspect(
    patent_id: str = typer.Argument(...),
    run_id: str = typer.Option("main", "--run-id"),
) -> None:
    """Print nodes, edges, and the novelty subgraph."""
    from patentagent.dkg import dkg_path, format_inspection
    from patentagent.storage import read_json

    path = dkg_path(_ctx(run_id), patent_id)
    if not path.exists():
        raise typer.BadParameter(f"No graph at {path}. Run build-dkg --run-id {run_id} first.")
    print(format_inspection(read_json(path)))


@app.command("full-run")
def full_run() -> None:
    """Preflight, then the one-hour concurrent run, judge, and concurrency sweep."""
    from patentagent.fullrun import run_full

    _require("generator")
    _require("judge")
    try:
        run_full(_config(), _root())
    except BudgetExceeded as exc:
        _abort(_ctx(str(_config()["full_run"]["run_id"])), exc)
        raise typer.Exit(code=2) from exc


@app.command()
def run(
    condition: str = typer.Option("all", "--condition"),
    patents: str = typer.Option("all", "--patents"),
    run_id: str = typer.Option(..., "--run-id"),
    stop_eps: float | None = typer.Option(None, "--stop-eps"),
) -> None:
    """Run single, naive, score_guided, or all. Finished patents are skipped."""
    from patentagent.loop import execute

    _require("generator")
    ctx = _ctx(run_id)
    try:
        execute(_patents(patents), ctx, condition, stop_eps=stop_eps)
    except BudgetExceeded as exc:
        _abort(ctx, exc)
        raise typer.Exit(code=2) from exc


@app.command()
def smoke(run_id: str | None = typer.Option(None, "--run-id")) -> None:
    """Three patents, few iterations, all conditions, then the judge."""
    from patentagent.data import load_patents
    from patentagent.judge import judge_run
    from patentagent.loop import execute

    config = _config()
    n_domains = len(config["data"]["domains"])
    preview = plan_cost(config, n_patents=n_domains, iters=int(config["smoke"]["iterations"]))
    print(format_plan(preview))
    if float(preview["usd_total"]) > 1.0:
        print("Smoke estimate is above $1. No API call was sent.")
        raise typer.Exit(code=2)
    _require("generator")
    _require("judge")
    config["loop"]["max_iters"] = int(config["smoke"]["iterations"])
    config["loop"]["convergence_eps"] = 0.0
    selected = _smoke_patents(load_patents(_root()))
    ctx = _ctx(run_id or str(config["smoke"]["run_id"]), config)
    try:
        execute(selected, ctx, "all")
        judge_run(selected, ctx)
    except BudgetExceeded as exc:
        _abort(ctx, exc)
        raise typer.Exit(code=2) from exc
    _print_cost(ctx.run_id)
    _print_trajectory(ctx.run_id)


@app.command()
def judge(
    run_id: str = typer.Option(..., "--run-id"),
    patents: str = typer.Option("all", "--patents"),
) -> None:
    """Pairwise outside judgments for a finished run."""
    from patentagent.judge import judge_run

    _require("judge")
    ctx = _ctx(run_id)
    try:
        judge_run(_patents(patents), ctx)
    except BudgetExceeded as exc:
        _abort(ctx, exc)
        raise typer.Exit(code=2) from exc


@app.command("export-review")
def export_review(run_id: str = typer.Option(..., "--run-id")) -> None:
    """Write a blinded manual-review CSV and the hidden label key."""
    from patentagent.data import load_patents
    from patentagent.review_export import export_review as build

    build(load_patents(_root()), _ctx(run_id))


@app.command("import-review")
def import_review(
    run_id: str = typer.Option(..., "--run-id"),
    file: Path = typer.Option(..., "--file"),
) -> None:
    """Score filled human ranks against the judge."""
    from patentagent.review_export import import_review as load

    load(_ctx(run_id), file)


@app.command("concurrency-sweep")
def concurrency_sweep(patents: str = typer.Option("all", "--patents")) -> None:
    """Score-guided loop at concurrency 1, 2, 4, and 8 with the cache off."""
    from patentagent.concurrency import sweep

    _require("generator")
    config = _config()
    ctx = _ctx(str(config["concurrency"]["run_id"]), config)
    try:
        sweep(_patents(patents), ctx)
    except BudgetExceeded as exc:
        _abort(ctx, exc)
        raise typer.Exit(code=2) from exc


@app.command()
def analyze(run_id: str = typer.Option(..., "--run-id")) -> None:
    """Write tables, figures, and headline numbers for whatever outputs exist."""
    from patentagent.analysis import run_all

    root = _root()
    run_dir = root / "runs" / run_id
    if not run_dir.exists():
        raise typer.BadParameter(f"No run directory at {run_dir}.")
    run_all(run_dir, root / "results", _config(), root)


def _abort(ctx: RunContext, exc: BudgetExceeded) -> None:
    from patentagent.storage import read_json, write_json

    path = ctx.run_dir() / "metadata.json"
    meta = read_json(path, {})
    meta["aborted"] = "budget"
    meta["budget_error"] = str(exc)
    write_json(path, meta)
    print(str(exc))
    print(f"Saved abort state to {path}")


def main() -> None:
    _load_env()
    app()


if __name__ == "__main__":
    main()
