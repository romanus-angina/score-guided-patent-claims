"""E2: pairwise judge outcomes, length, coverage, gaming, and human agreement."""

from __future__ import annotations

from pathlib import Path

from sklearn.metrics import cohen_kappa_score

from patentagent.analysis.common import MissingInputs
from patentagent.analysis.stats import fmt, proportion_ci, write_csv, write_latex
from patentagent.storage import read_json, write_json

PAIRS = (("score_guided", "single"), ("score_guided", "naive"), ("naive", "single"))


def _judgments(run_dir: Path) -> list[dict]:
    folder = run_dir / "judgments"
    if not folder.exists():
        raise MissingInputs(f"No judgments in {folder}. Run judge first.")
    rows = [read_json(path) for path in sorted(folder.glob("*.json"))]
    rows = [row for row in rows if row.get("finished")]
    if not rows:
        raise MissingInputs(f"No finished judgments in {folder}.")
    return rows


def _comparison(judgment: dict, left: str, right: str) -> dict | None:
    for item in judgment.get("comparisons") or []:
        if item.get("pair") == [left, right]:
            return item
    return None


def run_e2(run_dir: Path, results: Path, config: dict, root: Path) -> dict:
    rows = _judgments(run_dir)
    resamples = int(config["analysis"]["bootstrap_resamples"])
    seed = int(config["analysis"]["bootstrap_seed"])
    summary = []
    for index, (left, right) in enumerate(PAIRS):
        outcomes = []
        for judgment in rows:
            comparison = _comparison(judgment, left, right)
            if not comparison or comparison.get("skipped"):
                continue
            outcomes.append(comparison.get("winner"))
        n = len(outcomes)
        record = {"pair": f"{left} vs {right}", "n": n}
        for label, name in ((left, "win"), (right, "loss"), ("tie", "tie")):
            flags = [item == label for item in outcomes]
            estimate = proportion_ci(flags, resamples, seed + index)
            record[f"{name}_rate"] = estimate["mean"]
            record[f"{name}_lo"] = estimate["lo"]
            record[f"{name}_hi"] = estimate["hi"]
            record[f"{name}_count"] = int(sum(flags))
        summary.append(record)
    write_csv(results / "e2_pairs.csv", summary)
    write_latex(
        results / "e2_pairs.tex",
        ["Pair", "Win", "Tie", "Loss", "Win 95% CI"],
        [
            [
                row["pair"],
                fmt(row["win_rate"]),
                fmt(row["tie_rate"]),
                fmt(row["loss_rate"]),
                f"[{fmt(row['win_lo'])}, {fmt(row['win_hi'])}]",
            ]
            for row in summary
        ],
    )
    criteria = list(config["judge"]["criteria"])
    criterion_rows = []
    for criterion in criteria:
        totals = {"A": [], "B": []}
        # Stored per order; average the raw criterion scores across both orders is position-dependent.
        # Report the mean score each condition received when shown, labeled by condition after unswapping.
        by_condition: dict[str, list[float]] = {}
        for judgment in rows:
            for comparison in judgment.get("comparisons") or []:
                for order in comparison.get("orders") or []:
                    raw = order.get("raw") or {}
                    scores = raw.get("scores") if isinstance(raw, dict) else None
                    if not isinstance(scores, dict) or criterion not in scores:
                        continue
                    cell = scores[criterion]
                    if not isinstance(cell, dict):
                        continue
                    for side, condition in (("A", order.get("a")), ("B", order.get("b"))):
                        try:
                            by_condition.setdefault(condition, []).append(float(cell[side]))
                        except (TypeError, ValueError, KeyError):
                            continue
        for condition, values in by_condition.items():
            criterion_rows.append(
                {
                    "criterion": criterion,
                    "condition": condition,
                    "mean": sum(values) / len(values) if values else None,
                    "n": len(values),
                }
            )
        del totals
    write_csv(results / "e2_criteria.csv", criterion_rows)
    length_rows = []
    coverage_rows = []
    fields = (
        "lenient_recall",
        "lenient_precision",
        "lenient_f1",
        "strict_recall",
        "strict_precision",
        "strict_f1",
    )
    for condition in ("single", "naive", "score_guided"):
        lengths = [float((row.get("lengths") or {}).get(condition) or 0) for row in rows if (row.get("lengths") or {}).get(condition) is not None]
        collected: dict[str, list[float]] = {field: [] for field in fields}
        for row in rows:
            value = (row.get("coverage") or {}).get(condition)
            if isinstance(value, (int, float)):
                collected["lenient_recall"].append(float(value))
                continue
            if not isinstance(value, dict):
                continue
            for field in fields:
                if value.get(field) is not None:
                    collected[field].append(float(value[field]))
        record = {"condition": condition, "n": len(lengths)}
        for field, values in collected.items():
            record[field] = sum(values) / len(values) if values else None
        length_rows.append({"condition": condition, "mean_tokens": sum(lengths) / len(lengths) if lengths else None, "n": len(lengths)})
        coverage_rows.append(record)
    write_csv(results / "e2_length.csv", length_rows)
    write_csv(results / "e2_coverage.csv", coverage_rows)
    flags = []
    for judgment in rows:
        for flag in judgment.get("gaming_flags") or []:
            flags.append({"patent_id": judgment["patent_id"], **flag})
    write_csv(results / "e2_gaming.csv", flags or [{"patent_id": "", "note": "none"}])
    _gaming_examples(run_dir, flags, results / "gaming_examples.md")
    identical = sum(
        1
        for row in rows
        for comparison in row.get("comparisons") or []
        if comparison.get("identical")
    )
    kappa = _kappa(run_dir, root, results)
    print(f"Identical-claim ties: {identical}")
    return {
        "pairs": summary,
        "n_identical_ties": identical,
        "n_gaming_flags": len(flags),
        "mean_length": length_rows,
        "mean_coverage": coverage_rows,
        "kappa": kappa,
    }


def _gaming_examples(run_dir: Path, flags: list[dict], path: Path) -> None:
    ranked = sorted(flags, key=lambda item: float(item.get("b_delta") or 0), reverse=True)[:3]
    lines = ["# Gaming examples", ""]
    if not ranked:
        lines.append("No gaming flags.")
    for item in ranked:
        state_path = run_dir / "patents" / str(item["patent_id"]) / "score_guided.json"
        state = read_json(state_path, {})
        initial = (state.get("iterations") or [{}])[0].get("claim", "")
        lines.extend(
            [
                f"## {item['patent_id']}",
                "",
                f"Pair winner: {item.get('winner')}  B delta: {item.get('b_delta')}",
                "",
                "Initial claim:",
                "",
                initial,
                "",
                "Best-U claim:",
                "",
                state.get("best_claim") or "",
                "",
                "Judge rationale:",
                "",
                item.get("rationale") or "",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _kappa(run_dir: Path, root: Path, results: Path) -> dict:
    review = results / "manual_review.csv"
    key = results / "manual_review_key.csv"
    if not review.exists() or not key.exists():
        print("SKIP human agreement: results/manual_review.csv or the key file is missing.")
        return {"skipped": "manual review file is missing"}
    import csv

    with review.open(encoding="utf-8", newline="") as handle:
        filled = list(csv.DictReader(handle))
    with key.open(encoding="utf-8", newline="") as handle:
        keys = {row["patent_id"]: row for row in csv.DictReader(handle)}
    human = []
    for row in filled:
        mapping = keys.get(row["patent_id"])
        if mapping is None:
            continue
        try:
            ranks = {mapping[label]: int(float(row[f"rank_{label}"])) for label in ("X", "Y", "Z")}
        except (TypeError, ValueError):
            continue
        human.append({"patent_id": row["patent_id"], "ranks": ranks})
    if not human:
        print("SKIP human agreement: rank columns are empty.")
        return {"skipped": "rank columns are empty"}
    return agreement_from_ranks_rows(run_dir, human, results)


def agreement_from_ranks(run_ctx, human: list[dict]) -> dict:
    return agreement_from_ranks_rows(run_ctx.run_dir(), human, run_ctx.resolved_root() / "results")


def agreement_from_ranks_rows(run_dir: Path, human: list[dict], results: Path) -> dict:
    judge_labels = []
    human_labels = []
    for row in human:
        judgment = read_json(run_dir / "judgments" / f"{row['patent_id']}.json", {})
        ranks = row["ranks"]
        for left, right in PAIRS:
            if left not in ranks or right not in ranks:
                continue
            if ranks[left] < ranks[right]:
                human_labels.append(left)
            elif ranks[right] < ranks[left]:
                human_labels.append(right)
            else:
                human_labels.append("tie")
            comparison = _comparison(judgment, left, right) if judgment else None
            judge_labels.append((comparison or {}).get("winner") or "tie")
    if not judge_labels:
        payload = {"n_pairs": 0, "kappa": None}
    else:
        kappa = float(cohen_kappa_score(human_labels, judge_labels))
        payload = {"n_pairs": len(judge_labels), "kappa": kappa, "human": human_labels, "judge": judge_labels}
    write_json(results / "human_agreement.json", payload)
    return payload
