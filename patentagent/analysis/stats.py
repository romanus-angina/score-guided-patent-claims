"""Bootstrap intervals, Wilcoxon tests, and table writers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import wilcoxon


def bootstrap_ci(values: list[float], n_resamples: int, seed: int, alpha: float = 0.05) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        draw = rng.integers(0, array.size, array.size)
        means[index] = array[draw].mean()
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {"mean": float(array.mean()), "lo": float(lo), "hi": float(hi), "n": int(array.size)}


def proportion_ci(flags: list[bool], n_resamples: int, seed: int) -> dict[str, Any]:
    return bootstrap_ci([1.0 if flag else 0.0 for flag in flags], n_resamples, seed)


def paired_wilcoxon(initial: list[float], final: list[float]) -> dict[str, Any]:
    before = np.asarray(initial, dtype=float)
    after = np.asarray(final, dtype=float)
    delta = after - before
    nonzero = int(np.sum(~np.isclose(delta, 0.0)))
    if nonzero == 0:
        return {"statistic": 0.0, "pvalue": 1.0, "n_nonzero": 0}
    try:
        result = wilcoxon(before, after, zero_method="wilcox", alternative="two-sided", method="auto")
    except ValueError as exc:
        return {"statistic": None, "pvalue": None, "n_nonzero": nonzero, "error": str(exc)}
    return {"statistic": float(result.statistic), "pvalue": float(result.pvalue), "n_nonzero": nonzero}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _escape(value: Any) -> str:
    text = "" if value is None else str(value)
    for old, new in (("\\", "\\textbackslash "), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#"), ("$", "\\$")):
        text = text.replace(old, new)
    return text


def write_latex(path: Path, headers: list[str], rows: list[list[Any]], align: str | None = None) -> None:
    spec = align or ("l" + "r" * (len(headers) - 1))
    lines = [f"\\begin{{tabular}}{{{spec}}}", "\\hline", " & ".join(_escape(header) for header in headers) + " \\\\", "\\hline"]
    for row in rows:
        lines.append(" & ".join(_escape(cell) for cell in row) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)
