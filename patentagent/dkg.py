"""Disclosure knowledge graph: one extraction call, then a betweenness novelty subgraph."""

from __future__ import annotations

from typing import Any

import networkx as nx

from patentagent.llm import RunContext, call_llm
from patentagent.localmodels import normalize_name
from patentagent.storage import read_json, write_json


def dkg_path(run_ctx: RunContext, patent_id: str):
    return run_ctx.run_dir() / "dkg" / f"{patent_id}.json"


def _messages(patent: dict[str, Any], config: dict[str, Any]) -> list[dict[str, str]]:
    types = ", ".join(config["dkg"]["entity_types"])
    cap = int(config["dkg"]["max_triples"])
    return [
        {
            "role": "system",
            "content": (
                "You extract a disclosure knowledge graph from a patent invention description. "
                "Return only a JSON object with the key \"triples\"."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Extract at most {cap} technical triples. Each triple has subject, subject_type, "
                "relation, object, and object_type. "
                f"Types must be one of: {types}. "
                "Use technical entities only, as canonical short noun phrases. "
                "Relations are short verb phrases. Skip legal boilerplate, headings, and figure numbers.\n\n"
                f"Title: {patent.get('title', '')}\n"
                f"Summary: {patent.get('summary', '')}\n"
                f"Description: {patent.get('description', '')}"
            ),
        },
    ]


def _triples_from_parsed(parsed: Any) -> list[dict[str, str]]:
    if isinstance(parsed, dict):
        raw = parsed.get("triples", [])
    elif isinstance(parsed, list):
        raw = parsed
    else:
        raw = []
    rows = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        rows.append(
            {
                "subject": str(item.get("subject") or "").strip(),
                "subject_type": str(item.get("subject_type") or "other").strip(),
                "relation": str(item.get("relation") or "").strip(),
                "object": str(item.get("object") or "").strip(),
                "object_type": str(item.get("object_type") or "other").strip(),
            }
        )
    return rows


def build_graph(triples: list[dict[str, str]], config: dict[str, Any]) -> dict[str, Any]:
    allowed = set(config["dkg"]["entity_types"])
    nodes: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for triple in triples:
        subject = normalize_name(triple["subject"])
        obj = normalize_name(triple["object"])
        if not subject or not obj:
            continue
        subject_type = triple["subject_type"] if triple["subject_type"] in allowed else "other"
        object_type = triple["object_type"] if triple["object_type"] in allowed else "other"
        _merge_node(nodes, subject, subject_type, triple["subject"])
        _merge_node(nodes, obj, object_type, triple["object"])
        relation = " ".join(triple["relation"].lower().split()) or "related to"
        key = (subject, relation, obj)
        if key in seen_edges:
            continue
        seen_edges.add(key)
        edges.append({"source": subject, "relation": relation, "target": obj})

    graph = nx.DiGraph()
    for node_id, payload in nodes.items():
        graph.add_node(node_id, type=payload["type"])
    for edge in edges:
        graph.add_edge(edge["source"], edge["target"], relation=edge["relation"])

    undirected = graph.to_undirected()
    centrality = nx.betweenness_centrality(undirected) if graph.number_of_nodes() else {}
    ranked = sorted(centrality, key=lambda node: (-centrality[node], node))
    top_k = ranked[: int(config["dkg"]["novelty_top_k"])]
    selected = set(top_k)
    if config["dkg"].get("include_neighbors", True):
        for node in top_k:
            selected.update(undirected.neighbors(node))
    novelty_edges = [
        edge for edge in edges if edge["source"] in selected and edge["target"] in selected
    ]
    node_rows = [
        {
            "id": node_id,
            "type": payload["type"],
            "raw_names": payload["raw_names"],
            "betweenness": float(centrality.get(node_id, 0.0)),
        }
        for node_id, payload in sorted(nodes.items())
    ]
    return {
        "nodes": node_rows,
        "edges": edges,
        "novelty_nodes": sorted(selected),
        "novelty_edges": novelty_edges,
    }


def _merge_node(nodes: dict[str, dict[str, Any]], node_id: str, node_type: str, raw: str) -> None:
    current = nodes.get(node_id)
    if current is None:
        nodes[node_id] = {"type": node_type, "raw_names": [raw] if raw else []}
        return
    if raw and raw not in current["raw_names"]:
        current["raw_names"].append(raw)
    if current["type"] == "other" and node_type != "other":
        current["type"] = node_type


def extract_dkg(patent: dict[str, Any], run_ctx: RunContext) -> dict[str, Any]:
    path = dkg_path(run_ctx, str(patent["id"]))
    if path.exists():
        return read_json(path)
    ctx = run_ctx.child(patent_id=str(patent["id"]), condition="shared", iteration=0)
    result = call_llm(
        "dkg_extract",
        _messages(patent, run_ctx.config),
        "generator",
        ctx,
        response_format={"type": "json_object"},
    )
    graph = build_graph(_triples_from_parsed(result.parsed), run_ctx.config)
    payload = {
        "patent_id": str(patent["id"]),
        "triples": _triples_from_parsed(result.parsed),
        **graph,
        "usage": {
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost_usd": result.cost_usd,
            "cache_hit": result.cache_hit,
        },
    }
    write_json(path, payload)
    return payload


def format_inspection(graph: dict[str, Any]) -> str:
    lines = [f"Patent {graph.get('patent_id', '')}", f"Nodes ({len(graph.get('nodes', []))})"]
    for node in graph.get("nodes", []):
        lines.append(
            f"  {node['id']}  type={node.get('type')}  betweenness={float(node.get('betweenness', 0)):.4f}"
        )
    lines.append(f"Edges ({len(graph.get('edges', []))})")
    for edge in graph.get("edges", []):
        lines.append(f"  {edge['source']} --{edge['relation']}--> {edge['target']}")
    novelty = set(graph.get("novelty_nodes", []))
    lines.append(f"Novelty subgraph G_N ({len(novelty)} nodes)")
    lines.append("  nodes: " + ", ".join(graph.get("novelty_nodes", [])))
    lines.append(f"  edges ({len(graph.get('novelty_edges', []))})")
    for edge in graph.get("novelty_edges", []):
        lines.append(f"  {edge['source']} --{edge['relation']}--> {edge['target']}")
    return "\n".join(lines)
