"""E4: offline early-stop replay, element-cache savings, and concurrency if it was run."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from patentagent.analysis.common import iter_calls, iter_local, require_states
from patentagent.analysis.figures import apply_style, save
from patentagent.analysis.stats import fmt, write_csv, write_latex
from patentagent.storage import read_json


def _stop_index(utilities: list[float], eps: float, patience: int) -> int:
    for end in range(patience, len(utilities)):
        deltas = [utilities[index] - utilities[index - 1] for index in range(end - patience + 1, end + 1)]
        if all(delta <= eps for delta in deltas):
            return end
    return len(utilities) - 1


def run_e4(run_dir: Path, results: Path, config: dict, root: Path) -> dict:
    states = require_states(run_dir, "score_guided")
    patience = int(config["analysis"]["early_stop_patience"])
    rows = []
    for eps in config["analysis"]["early_stop_eps"]:
        stops, finals, fulls, tokens, costs = [], [], [], [], []
        for state in states:
            iterations = state["iterations"]
            utilities = [float(row["scores"]["U"]) for row in iterations]
            index = _stop_index(utilities, float(eps), patience)
            stops.append(iterations[index]["iteration"])
            finals.append(utilities[index])
            fulls.append(utilities[-1])
            tokens.append(sum(int(row.get("input_tokens") or 0) + int(row.get("output_tokens") or 0) for row in iterations[: index + 1]))
            costs.append(sum(float(row.get("cost_usd") or 0) for row in iterations[: index + 1]))
        retained = []
        for final, full in zip(finals, fulls):
            retained.append(100.0 if full == 0 else 100.0 * final / full)
        rows.append(
            {
                "eps": eps,
                "mean_stop_iteration": sum(stops) / len(stops),
                "mean_u": sum(finals) / len(finals),
                "mean_full_u": sum(fulls) / len(fulls),
                "mean_tokens": sum(tokens) / len(tokens),
                "mean_usd": sum(costs) / len(costs),
                "pct_u_retained": sum(retained) / len(retained),
            }
        )
    write_csv(results / "e4_early_stop.csv", rows)
    write_latex(
        results / "e4_early_stop.tex",
        ["eps", "Stop iter", "U", "Tokens", "USD", "% U kept"],
        [
            [
                row["eps"],
                fmt(row["mean_stop_iteration"], 2),
                fmt(row["mean_u"]),
                fmt(row["mean_tokens"], 0),
                fmt(row["mean_usd"], 4),
                fmt(row["pct_u_retained"], 1),
            ]
            for row in rows
        ],
    )
    _plot(states, rows, results / "e4_tokens.pdf", config)
    cache = _cache_stats(run_dir)
    prompts = _prompt_repeat_stats(run_dir)
    concurrency = _concurrency(root, results)
    return {
        "early_stop": rows,
        "element_cache": cache,
        "prompt_would_have_cached": prompts,
        "concurrency": concurrency,
    }


def _plot(states: list[dict], rows: list[dict], path: Path, config: dict) -> None:
    width, height = apply_style(config)
    fig, ax = plt.subplots(figsize=(width, height))
    curves_x = []
    curves_y = []
    for state in states:
        cumulative = 0
        xs, ys = [], []
        for row in state["iterations"]:
            cumulative += int(row.get("input_tokens") or 0) + int(row.get("output_tokens") or 0)
            xs.append(cumulative)
            ys.append(float(row["scores"]["U"]))
        curves_x.append(xs)
        curves_y.append(ys)
    length = max(len(row) for row in curves_x)
    mean_x, mean_y = [], []
    for step in range(length):
        xs = [row[step] for row in curves_x if len(row) > step]
        ys = [row[step] for row in curves_y if len(row) > step]
        if xs:
            mean_x.append(sum(xs) / len(xs))
            mean_y.append(sum(ys) / len(ys))
    ax.plot(mean_x, mean_y, label="score-guided")
    for row in rows:
        ax.axvline(row["mean_tokens"], linewidth=0.6)
    ax.set_xlabel("Cumulative tokens")
    ax.set_ylabel("Mean U")
    ax.legend(frameon=False)
    save(fig, path)


def _cache_stats(run_dir: Path) -> dict:
    hits = misses = 0
    saved = 0.0
    for row in iter_local(run_dir):
        if row.get("stage") != "element_cache":
            continue
        hits += int(row.get("hits") or 0)
        misses += int(row.get("misses") or 0)
        saved += float(row.get("time_saved_s") or 0)
    total = hits + misses
    stats = {
        "hits": hits,
        "misses": misses,
        "hit_rate": (hits / total) if total else None,
        "time_saved_s": saved,
    }
    print(
        f"Element cache hit rate: {stats['hit_rate']}  time saved: {saved:.3f}s"
        if stats["hit_rate"] is not None
        else "Element cache has no recorded lookups."
    )
    return stats


def _prompt_repeat_stats(run_dir: Path) -> dict:
    rows = [row for row in iter_calls(run_dir) if not row.get("error")]
    if not rows:
        print("No calls to measure a prompt-level cache rate.")
        return {"n": 0, "would_have_cached": 0, "rate": None}
    flagged = sum(1 for row in rows if row.get("would_have_cached"))
    rate = flagged / len(rows)
    print(f"Prompt-level would_have_cached rate: {rate:.3f} ({flagged}/{len(rows)})")
    return {"n": len(rows), "would_have_cached": flagged, "rate": rate}


def _concurrency(root: Path, results: Path) -> dict:
    path = root / "runs" / "concurrency" / "summary.json"
    if not path.exists():
        print("SKIP concurrency figure: runs/concurrency/summary.json is missing.")
        return {"skipped": "concurrency sweep was not run"}
    summary = read_json(path)
    rows = summary.get("levels") or []
    write_csv(results / "e4_concurrency.csv", rows)
    write_latex(
        results / "e4_concurrency.tex",
        ["Concurrency", "Wall s", "Iter/min", "429s", "Wait s"],
        [
            [row.get("concurrency"), fmt(row.get("wall_s"), 1), fmt(row.get("iterations_per_minute"), 2), row.get("n_429"), fmt(row.get("rate_limit_wait_s"), 2)]
            for row in rows
        ],
    )
    import matplotlib.pyplot as plt

    from patentagent.analysis.figures import apply_style, save

    width, height = apply_style(summary.get("config_style") or {"analysis": {"figure_width_in": 3.5, "figure_height_in": 2.4, "font_pt": 8}})
    fig, ax = plt.subplots(figsize=(width, height))
    ax.plot([row["concurrency"] for row in rows], [row["iterations_per_minute"] for row in rows], marker="o")
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Iterations per minute")
    save(fig, results / "e4_concurrency.pdf")
    return summary
