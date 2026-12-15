"""HUPD loading, filtering, and the processed splits.

``patents.jsonl`` is the pipeline input and has no claims.
``held_out_claims.jsonl`` is written here and may be read only by the judge and the analysis.
"""

from __future__ import annotations

import json
import random
import tarfile
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm

from patentagent.config import project_root
from patentagent.storage import read_json, write_json
from patentagent.tokens import count_tokens

PATENTS_NAME = "patents.jsonl"
HELD_OUT_NAME = "held_out_claims.jsonl"


def processed_dir(root: Path | None = None) -> Path:
    return (root or project_root()) / "data" / "processed"


def raw_dir(root: Path | None = None) -> Path:
    return (root or project_root()) / "data" / "raw"


def patents_path(root: Path | None = None) -> Path:
    return processed_dir(root) / PATENTS_NAME


def held_out_path(root: Path | None = None) -> Path:
    return processed_dir(root) / HELD_OUT_NAME


def domain_for_cpc(cpc: Any, domains: dict[str, list[str]]) -> str | None:
    label = "".join(str(cpc).split()).upper()
    if not label or label in {"NAN", "NONE", "NAT"}:
        return None
    for name, prefixes in domains.items():
        for prefix in prefixes:
            needle = "".join(str(prefix).split()).upper()
            if needle and label.startswith(needle):
                return name
    return None


def split_claims(claims: Any) -> list[str]:
    if claims is None:
        return []
    if isinstance(claims, list):
        pieces: list[str] = []
        for item in claims:
            if isinstance(item, str):
                text = item.strip()
            elif isinstance(item, dict):
                text = str(item.get("text") or item.get("claim") or item.get("claim_text") or "").strip()
            else:
                text = str(item).strip()
            if text:
                pieces.append(text)
        return pieces
    text = str(claims).strip()
    if not text:
        return []
    import re

    # HUPD often stores every claim in one paragraph: "... period. 2. The method ..."
    parts = re.split(r"(?:\n\s*|\s+)(?=\d{1,3}\.\s+[A-Z])", text)
    cleaned: list[str] = []
    for part in parts:
        part = re.sub(r"^\s*\d{1,3}\.\s+", "", part).strip()
        if part:
            cleaned.append(part)
    return cleaned or [text]


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and pd.isna(value):
        return ""
    return str(value).strip()


def load_patents(root: Path | None = None) -> list[dict[str, Any]]:
    path = patents_path(root)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run prepare-data first.")
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_held_out(root: Path | None = None) -> dict[str, dict[str, Any]]:
    path = held_out_path(root)
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run prepare-data first.")
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            rows[str(item["id"])] = item
    return rows


def select_patents(patents: list[dict[str, Any]], spec: str) -> list[dict[str, Any]]:
    if spec == "all":
        return list(patents)
    if spec.isdigit():
        return list(patents[: int(spec)])
    wanted = [piece.strip() for piece in spec.split(",") if piece.strip()]
    by_id = {str(row["id"]): row for row in patents}
    missing = [item for item in wanted if item not in by_id]
    if missing:
        raise KeyError(f"Unknown patent id(s): {', '.join(missing)}")
    return [by_id[item] for item in wanted]


def _download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        total = int(response.headers.get("Content-Length") or 0)
        with temporary.open("wb") as handle, tqdm(
            total=total or None,
            unit="B",
            unit_scale=True,
            desc=dest.name,
        ) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                bar.update(len(chunk))
    temporary.replace(dest)
    return dest


def _try_load_dataset(dataset_name: str) -> Any | None:
    try:
        from datasets import load_dataset
    except Exception as exc:
        print(f"datasets library is not usable ({exc}). Downloading raw HUPD files.")
        return None
    try:
        dataset = load_dataset(dataset_name, name="sample", split="train", trust_remote_code=True)
    except Exception as exc:
        print(f"load_dataset failed ({type(exc).__name__}: {exc}).")
        print("Falling back to the Hugging Face metadata feather and per-application JSON.")
        return None
    columns = list(getattr(dataset, "column_names", []) or [])
    print("load_dataset fields:", ", ".join(columns))
    return dataset


def _read_metadata(path: Path) -> pd.DataFrame:
    frame = pd.read_feather(path)
    print(f"Metadata columns ({len(frame)} rows): {', '.join(map(str, frame.columns))}")
    return frame


def _candidates(frame: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, dict[str, str]]:
    decision = str(cfg["decision"]).upper()
    domains = cfg["domains"]
    wanted: dict[str, dict[str, str]] = {}
    decisions = frame["decision"].astype(str).str.upper()
    accepted = frame.loc[decisions.eq(decision)]
    for row in accepted.itertuples(index=False):
        cpc = getattr(row, "main_cpc_label", "")
        domain = domain_for_cpc(cpc, domains)
        if domain is None:
            continue
        app = str(getattr(row, "application_number"))
        wanted[app] = {
            "domain": domain,
            "cpc": _as_text(cpc),
            "title": _as_text(getattr(row, "invention_title", "")),
        }
    counts: dict[str, int] = {}
    for item in wanted.values():
        counts[item["domain"]] = counts.get(item["domain"], 0) + 1
    print("Accepted candidates before the length filter:")
    for domain in domains:
        print(f"  {domain:12} {counts.get(domain, 0)}")
    return wanted


def _description_parts(record: dict[str, Any], fields: list[str]) -> tuple[str, str]:
    summary = _as_text(record.get("summary"))
    detailed = ""
    for name in fields:
        if name == "summary":
            continue
        detailed = _as_text(record.get(name))
        if detailed:
            break
    if not detailed:
        for name in ("full_description", "detailed_description", "description"):
            detailed = _as_text(record.get(name))
            if detailed:
                break
    return summary, detailed


def _scan_archive(
    archive: Path,
    wanted: dict[str, dict[str, str]],
    cfg: dict[str, Any],
    seen: set[str],
) -> dict[str, list[dict[str, Any]]]:
    encoding = cfg.get("_encoding", "cl100k_base")
    max_tokens = int(cfg["max_description_tokens"])
    fields = list(cfg["description_token_fields"])
    kept: dict[str, list[dict[str, Any]]] = {name: [] for name in cfg["domains"]}
    printed_fields = False
    matched = 0
    errors = 0
    print(f"Scanning {archive.name}")
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            app = Path(member.name).stem
            if app not in wanted or app in seen:
                continue
            seen.add(app)
            matched += 1
            handle = tar.extractfile(member)
            if handle is None:
                errors += 1
                continue
            try:
                record = json.load(handle)
            except json.JSONDecodeError:
                errors += 1
                continue
            if not isinstance(record, dict):
                errors += 1
                continue
            if not printed_fields:
                print("JSON field names:", ", ".join(sorted(record.keys())))
                printed_fields = True
            summary, detailed = _description_parts(record, fields)
            tokens = count_tokens(summary + "\n" + detailed, encoding)
            if tokens > max_tokens or tokens == 0:
                continue
            meta = wanted[app]
            claims = split_claims(record.get("claims"))
            kept[meta["domain"]].append(
                {
                    "id": app,
                    "domain": meta["domain"],
                    "cpc": _as_text(record.get("main_cpc_label")) or meta["cpc"],
                    "title": _as_text(record.get("title")) or meta["title"],
                    "summary": summary,
                    "description": detailed,
                    "description_tokens": tokens,
                    "claim_1": claims[0] if claims else "",
                    "claims": claims,
                }
            )
            if matched % 250 == 0:
                sizes = ", ".join(f"{name}={len(rows)}" for name, rows in kept.items())
                print(f"  matched {matched} JSON files; short enough: {sizes}")
    print(f"  archive matches {matched}, json errors {errors}")
    return kept


def _merge(into: dict[str, list[dict[str, Any]]], extra: dict[str, list[dict[str, Any]]]) -> None:
    for domain, rows in extra.items():
        into.setdefault(domain, []).extend(rows)


def _sample(pools: dict[str, list[dict[str, Any]]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    n = int(cfg["n_per_domain"])
    seed = int(cfg["seed"])
    for domain in cfg["domains"]:
        rows = list(pools.get(domain, []))
        rng = random.Random(f"{seed}:{domain}")
        rng.shuffle(rows)
        take = rows[:n]
        if len(take) < n:
            print(f"WARNING: {domain} has {len(take)} patents under the token cap; requested {n}.")
        chosen.extend(take)
    return chosen


def _manifest(cfg: dict[str, Any], n_written: int) -> dict[str, Any]:
    return {
        "seed": int(cfg["seed"]),
        "n_per_domain": int(cfg["n_per_domain"]),
        "max_description_tokens": int(cfg["max_description_tokens"]),
        "decision": cfg["decision"],
        "domains": cfg["domains"],
        "n_written": n_written,
    }


def prepare_data(config: dict[str, Any], root: Path | None = None, force: bool = False) -> list[dict[str, Any]]:
    root = root or project_root()
    cfg = dict(config["data"])
    cfg["_encoding"] = config["llm"]["encoding"]
    manifest_path = processed_dir(root) / "manifest.json"
    if not force and manifest_path.exists() and patents_path(root).exists() and held_out_path(root).exists():
        previous = read_json(manifest_path, {})
        current = _manifest(cfg, int(previous.get("n_written") or 0))
        comparable = {key: current[key] for key in ("seed", "n_per_domain", "max_description_tokens", "decision", "domains")}
        old = {key: previous.get(key) for key in comparable}
        if old == comparable:
            rows = load_patents(root)
            print(f"Reusing {patents_path(root)} ({len(rows)} patents). Pass --force to rebuild.")
            _print_summary(rows)
            return rows

    dataset = _try_load_dataset(cfg["hf_dataset"])
    if dataset is not None:
        print("A datasets load succeeded, but this pipeline still filters the raw JSON so claims stay out of the input file.")

    meta_name = "hupd_metadata_jan16_2022-02-22.feather"
    meta_path = _download(cfg["metadata_url"], raw_dir(root) / meta_name)
    frame = _read_metadata(meta_path)
    wanted = _candidates(frame, cfg)
    archive = _download(cfg["sample_archive_url"], raw_dir(root) / "sample-jan-2016.tar.gz")
    seen: set[str] = set()
    pools = _scan_archive(archive, wanted, cfg, seen)

    short = [name for name in cfg["domains"] if len(pools.get(name, [])) < int(cfg["n_per_domain"])]
    if short and cfg.get("fallback_years"):
        print(f"Short domains after the January 2016 sample: {', '.join(short)}. Loading fallback years.")
        full_meta = _download(cfg["full_metadata_url"], raw_dir(root) / "hupd_metadata_2022-02-22.feather")
        full_frame = _read_metadata(full_meta)
        more = _candidates(full_frame, cfg)
        for app in seen:
            more.pop(app, None)
        for year in cfg["fallback_years"]:
            still = [name for name in cfg["domains"] if len(pools.get(name, [])) < int(cfg["n_per_domain"])]
            if not still:
                break
            url = cfg["year_archive_template"].format(year=year)
            year_path = _download(url, raw_dir(root) / f"{year}.tar.gz")
            _merge(pools, _scan_archive(year_path, more, cfg, seen))

    chosen = _sample(pools, cfg)
    processed_dir(root).mkdir(parents=True, exist_ok=True)
    with patents_path(root).open("w", encoding="utf-8") as patents, held_out_path(root).open("w", encoding="utf-8") as held:
        for row in chosen:
            public = {
                "id": row["id"],
                "domain": row["domain"],
                "cpc": row["cpc"],
                "title": row["title"],
                "summary": row["summary"],
                "description": row["description"],
            }
            patents.write(json.dumps(public, ensure_ascii=False) + "\n")
            private = {"id": row["id"], "claim_1": row["claim_1"], "claims": row["claims"]}
            held.write(json.dumps(private, ensure_ascii=False) + "\n")
    summary_rows = []
    for row in chosen:
        summary_rows.append({**{k: row[k] for k in ("id", "domain")}, "description_tokens": row["description_tokens"]})
    _print_summary_tokens(chosen)
    write_json(manifest_path, _manifest(cfg, len(chosen)))
    return load_patents(root)


def _print_summary(rows: list[dict[str, Any]]) -> None:
    encoding = "cl100k_base"
    enriched = []
    for row in rows:
        tokens = count_tokens((row.get("summary") or "") + "\n" + (row.get("description") or ""), encoding)
        enriched.append({**row, "description_tokens": tokens})
    _print_summary_tokens(enriched)


def _print_summary_tokens(rows: list[dict[str, Any]]) -> None:
    print(f"{'domain':12} {'n':>5} {'mean_tokens':>12} {'max_tokens':>12}")
    domains: dict[str, list[int]] = {}
    for row in rows:
        domains.setdefault(row["domain"], []).append(int(row["description_tokens"]))
    for domain, values in domains.items():
        mean = sum(values) / len(values) if values else 0.0
        print(f"{domain:12} {len(values):5d} {mean:12.1f} {max(values) if values else 0:12d}")
    print(f"{'all':12} {len(rows):5d}")
