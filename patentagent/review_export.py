"""Blind manual review sheet and the import of filled ranks."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

from patentagent.schedule import interleave_by_domain
from patentagent.storage import read_json


def _results_dir(root: Path) -> Path:
    path = root / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _allocate(domains: list[str], n_manual: int, available: dict[str, int]) -> dict[str, int]:
    usable = [domain for domain in domains if available.get(domain, 0) > 0]
    if not usable:
        return {}
    base = min(n_manual, sum(available.values()))
    counts = {domain: 0 for domain in usable}
    while sum(counts.values()) < base:
        progressed = False
        for domain in usable:
            if counts[domain] < available[domain] and sum(counts.values()) < base:
                counts[domain] += 1
                progressed = True
        if not progressed:
            break
    return counts


def _claims_for(run_ctx, patent_id: str) -> dict[str, str]:
    claims = {}
    for condition in ("single", "naive", "score_guided"):
        state = read_json(run_ctx.run_dir() / "patents" / patent_id / f"{condition}.json")
        if condition == "score_guided":
            claims[condition] = state.get("best_claim") or ""
        else:
            claims[condition] = state.get("final_claim") or ""
    return claims


def _row(config: dict[str, Any], patent: dict[str, Any], claims: dict[str, str], overlap: bool) -> tuple[dict[str, str], dict[str, str]]:
    patent_id = str(patent["id"])
    order = ["single", "naive", "score_guided"]
    local = random.Random(f"{config['review']['seed']}:{patent_id}")
    local.shuffle(order)
    labels = ["X", "Y", "Z"]
    mapping = dict(zip(labels, order))
    review = {
        "patent_id": patent_id,
        "title": patent.get("title") or "",
        "summary": patent.get("summary") or "",
        "claim_X": claims[mapping["X"]],
        "claim_Y": claims[mapping["Y"]],
        "claim_Z": claims[mapping["Z"]],
        "rank_X": "",
        "rank_Y": "",
        "rank_Z": "",
        "notes": "",
        "overlap": "yes" if overlap else "",
    }
    key = {
        "patent_id": patent_id,
        "X": mapping["X"],
        "Y": mapping["Y"],
        "Z": mapping["Z"],
        "run_id": "",
        "overlap": "yes" if overlap else "",
    }
    return review, key


def _write_sheet(path: Path, rows: list[dict[str, str]]) -> None:
    fields = ["reviewer", "patent_id", "title", "summary", "claim_X", "claim_Y", "claim_Z", "rank_X", "rank_Y", "rank_Z", "notes", "overlap"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def export_review(patents: list[dict[str, Any]], run_ctx, n_manual: int | None = None) -> Path:
    config = run_ctx.config
    root = run_ctx.resolved_root()
    n_manual = int(config["review"]["n_manual"] if n_manual is None else n_manual)
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for patent in patents:
        state_dir = run_ctx.run_dir() / "patents" / str(patent["id"])
        if not (state_dir / "score_guided.json").exists():
            continue
        by_domain.setdefault(patent["domain"], []).append(patent)
    counts = _allocate(list(config["data"]["domains"]), n_manual, {key: len(value) for key, value in by_domain.items()})
    rng = random.Random(int(config["review"]["seed"]))
    picked: list[dict[str, Any]] = []
    for domain, count in counts.items():
        pool = list(by_domain[domain])
        rng.shuffle(pool)
        picked.extend(pool[:count])
    ordered = interleave_by_domain(picked, list(config["data"]["domains"]))
    per_reviewer = int(config["review"].get("per_reviewer") or 3)
    reviewer_1 = ordered[:per_reviewer]
    reviewer_2 = ordered[per_reviewer : per_reviewer * 2]
    overlap = ordered[0] if ordered else None
    if overlap is not None and all(str(item["id"]) != str(overlap["id"]) for item in reviewer_2):
        reviewer_2 = reviewer_2 + [overlap]
    sheets = {"reviewer1": reviewer_1, "reviewer2": reviewer_2}
    results = _results_dir(root)
    review_path = results / "manual_review.csv"
    key_path = results / "manual_review_key.csv"
    combined: list[dict[str, str]] = []
    keys: list[dict[str, str]] = []
    seen: set[str] = set()
    for name, group in sheets.items():
        rows = []
        for patent in group:
            patent_id = str(patent["id"])
            review, key = _row(config, patent, _claims_for(run_ctx, patent_id), overlap is not None and patent_id == str(overlap["id"]))
            review["reviewer"] = name
            key["run_id"] = run_ctx.run_id
            key["reviewer"] = name
            rows.append(review)
            if patent_id not in seen:
                combined.append({field: review[field] for field in review if field != "reviewer"})
                keys.append({field: key[field] for field in key if field != "reviewer"})
                seen.add(patent_id)
        sheet_path = results / f"manual_review_{name}.csv"
        _write_sheet(sheet_path, rows)
        print(f"Wrote {sheet_path} ({len(rows)} patents)")
    _write_sheet(review_path, combined)
    with key_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["patent_id", "X", "Y", "Z", "run_id", "overlap"])
        writer.writeheader()
        writer.writerows(keys)
    if overlap is not None:
        print(f"Overlap patent reviewed by both reviewers: {overlap['id']} ({overlap.get('domain')})")
    print(f"Wrote {review_path}")
    print(f"Wrote {key_path}")
    return review_path


def _rank_map(row: dict[str, str], key: dict[str, str]) -> dict[str, int] | None:
    ranks = {}
    for label in ("X", "Y", "Z"):
        raw = (row.get(f"rank_{label}") or "").strip()
        if not raw:
            return None
        ranks[key[label]] = int(float(raw))
    return ranks


def import_review(run_ctx, review_file: Path) -> dict[str, Any]:
    from patentagent.analysis.e2_outside_eval import agreement_from_ranks

    key_path = run_ctx.resolved_root() / "results" / "manual_review_key.csv"
    with review_file.open(encoding="utf-8", newline="") as handle:
        filled = list(csv.DictReader(handle))
    with key_path.open(encoding="utf-8", newline="") as handle:
        keys = {row["patent_id"]: row for row in csv.DictReader(handle)}
    human = []
    for row in filled:
        key = keys.get(row["patent_id"])
        if key is None:
            continue
        ranks = _rank_map(row, key)
        if ranks is None:
            continue
        human.append({"patent_id": row["patent_id"], "ranks": ranks, "notes": row.get("notes") or ""})
    if not human:
        print("No filled ranks found. Expected rank_X, rank_Y, and rank_Z (1 = best).")
        return {"n": 0}
    result = agreement_from_ranks(run_ctx, human)
    print(f"Compared {result['n_pairs']} human pair decisions. Cohen's kappa = {result['kappa']}")
    return result
