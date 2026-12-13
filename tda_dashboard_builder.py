"""Build graph + chart payloads for the TDA Void RAG HTML dashboard."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import networkx as nx
from sklearn.decomposition import PCA


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _axis_t(point, origin, axis_u, span):
    return float(np.dot(point.astype("float64") - origin, axis_u) / (span + 1e-9))


def build_dashboard_payload(rag, grand_theory: str, is_valid: bool, validation_text: str) -> dict:
    """Returns graph_data, run_meta, chart_metrics for the HTML template."""
    th = rag.traversal_history
    source = th["source"]["text"]
    target = th["target"]["text"]
    src_emb = np.array(th["source"]["emb"], dtype="float64")
    tgt_emb = np.array(th["target"]["emb"], dtype="float64")
    axis = tgt_emb - src_emb
    span = float(np.linalg.norm(axis))
    axis_u = axis / (span + 1e-9)
    origin = src_emb

    # Background sample
    bg_papers = []
    n_bg = min(150, len(rag.doc_id_map))
    if n_bg > 0:
        for idx in random.sample(range(len(rag.doc_id_map)), n_bg):
            try:
                emb = rag.index.reconstruct(int(idx)).tolist()
                doc = rag.doc_store[rag.doc_id_map[idx]]
                bg_papers.append({"title": doc["title"], "abstract": doc["abstract"], "emb": emb})
            except Exception:
                continue

    all_nodes = [
        {"type": "source", "id": "source", "label": source, "emb": th["source"]["emb"], "details": "Source domain query."},
        {"type": "target", "id": "target", "label": target, "emb": th["target"]["emb"], "details": "Target domain query."},
    ]
    for hop in th["hops"]:
        h = hop["hop_index"]
        all_nodes.append({
            "type": "hop", "id": f"hop_{h}", "label": f"Void hop {h}",
            "emb": hop["void_centroid"], "details": f"Literature void (sparsity {hop.get('void_sparsity', 0):.4f}).",
            "theory": hop["theory"],
        })
        for b_idx, paper in enumerate(hop["boundary_papers"]):
            all_nodes.append({
                "type": "boundary", "id": f"paper_{h}_{b_idx}", "label": paper["title"][:80],
                "emb": paper["emb"], "details": paper.get("abstract", ""), "hop_index": h,
            })
    for i, paper in enumerate(bg_papers):
        all_nodes.append({
            "type": "background", "id": f"bg_{i}", "label": paper["title"][:60],
            "emb": paper["emb"], "details": paper.get("abstract", ""),
        })

    embeddings = np.array([n["emb"] for n in all_nodes], dtype="float64")
    projected = PCA(n_components=3).fit_transform(embeddings)
    for i, node in enumerate(all_nodes):
        node["x"], node["y"], node["z"] = float(projected[i, 0]), float(projected[i, 1]), float(projected[i, 2])
        del node["emb"]

    G = nx.Graph()
    for node in all_nodes:
        G.add_node(node["id"], **{k: v for k, v in node.items() if k != "id"})

    prev = "source"
    for hop in th["hops"]:
        hid = f"hop_{hop['hop_index']}"
        if G.has_node(hid):
            G.add_edge(prev, hid, link_type="trajectory")
            prev = hid
    G.add_edge(prev, "target", link_type="trajectory")

    for hop in th["hops"]:
        hid = f"hop_{hop['hop_index']}"
        for b_idx in range(len(hop["boundary_papers"])):
            pid = f"paper_{hop['hop_index']}_{b_idx}"
            if G.has_node(pid):
                G.add_edge(hid, pid, link_type="boundary")

    nodes_list = [{"id": n, **d} for n, d in G.nodes(data=True)]
    links_list = [{"source": u, "target": v, **d} for u, v, d in G.edges(data=True)]

    # Path progression & coherence
    prog_labels = ["Source"]
    prog_values = [0.0]
    hop_embs = []
    for hop in th["hops"]:
        te = rag.encoder.encode([hop["theory"]], convert_to_numpy=True)[0]
        hop_embs.append(te)
        prog_labels.append(f"Hop {hop['hop_index']}")
        prog_values.append(min(1.0, max(0.0, _axis_t(te, origin, axis_u, span))))
    prog_labels.append("Target")
    prog_values.append(1.0)

    coherence = 0.0
    if len(hop_embs) >= 2:
        sims = [_cosine_sim(hop_embs[i], hop_embs[i + 1]) for i in range(len(hop_embs) - 1)]
        coherence = float(np.mean(sims))

    deltas = [prog_values[i + 1] - prog_values[i] for i in range(len(prog_values) - 1)]
    mono = sum(1 for d in deltas if d > 0) / max(len(deltas), 1)
    path_score = 0.6 * mono + 0.4 * max(0.0, prog_values[-2] - prog_values[1] if len(prog_values) > 2 else 0)

    sparsities = [hop.get("void_sparsity", 0) for hop in th["hops"]]
    hop_meta = []
    for hop in th["hops"]:
        hop_meta.append({
            "hop_index": hop["hop_index"],
            "theory": hop["theory"],
            "void_sparsity": hop.get("void_sparsity", 0),
            "boundary_count": len(hop["boundary_papers"]),
            "boundary_titles": [p["title"] for p in hop["boundary_papers"]],
        })

    return {
        "graph_data": {"nodes": nodes_list, "links": links_list},
        "run_meta": {
            "source": source,
            "target": target,
            "corpus_size": len(rag.doc_id_map),
            "hop_count": len(th["hops"]),
            "is_valid": is_valid,
            "validation_text": validation_text,
            "grand_framework": grand_theory,
            "hops": hop_meta,
        },
        "chart_metrics": {
            "progression_labels": prog_labels,
            "progression_values": prog_values,
            "sparsity_labels": [f"Hop {i+1}" for i in range(len(sparsities))],
            "sparsity_values": sparsities,
            "boundary_labels": [f"Hop {h['hop_index']}" for h in th["hops"]],
            "boundary_counts": [len(h["boundary_papers"]) for h in th["hops"]],
            "avg_sparsity": float(np.mean(sparsities)) if sparsities else 0.0,
            "hop_coherence": coherence,
            "path_score": path_score,
        },
    }


def render_dashboard_html(
    rag,
    grand_theory: str,
    is_valid: bool,
    validation_text: str,
    output_filepath: str = "tda_void_visualization.html",
) -> str:
    import os
    import webbrowser

    payload = build_dashboard_payload(rag, grand_theory, is_valid, validation_text)
    template_path = Path(__file__).resolve().parent / "tda_void_dashboard.html"
    if not template_path.exists():
        raise FileNotFoundError(f"Dashboard template not found: {template_path}")

    template = template_path.read_text(encoding="utf-8")
    html = (
        template.replace("__GRAPH_DATA__", json.dumps(payload["graph_data"]))
        .replace("__RUN_META__", json.dumps(payload["run_meta"]))
        .replace("__CHART_METRICS__", json.dumps(payload["chart_metrics"]))
    )

    out = Path(output_filepath)
    out.write_text(html, encoding="utf-8")

    # Also save machine-readable run bundle
    bundle_path = out.with_suffix(".bundle.json")
    bundle_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        webbrowser.open(f"file:///{os.path.abspath(out)}")
    except Exception:
        pass

    return str(out.resolve())
