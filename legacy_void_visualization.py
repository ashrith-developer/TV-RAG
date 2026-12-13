"""Original TDA Void RAG visualization (pre-dashboard redesign)."""

from __future__ import annotations

import json
import os
import random
import webbrowser
from pathlib import Path

import networkx as nx
import numpy as np
from sklearn.decomposition import PCA


def render_legacy_html_visualization(
    rag,
    grand_theory: str,
    is_valid: bool,
    validation_text: str,
    output_filepath: str = "tda_void_visualization.html",
) -> str:
    if not rag.traversal_history:
        print("No traversal history found. Run multi_hop_void_discovery first.")
        return ""

    print("\nConstructing semantic knowledge graph visualization (legacy UI)...")

    num_background = min(200, len(rag.doc_id_map))
    bg_papers_data = []
    if num_background > 0:
        for idx in random.sample(range(len(rag.doc_id_map)), num_background):
            doc_id = rag.doc_id_map[idx]
            doc_info = rag.doc_store[doc_id]
            try:
                paper_emb = rag.index.reconstruct(int(idx)).tolist()
                bg_papers_data.append({
                    "title": doc_info["title"],
                    "abstract": doc_info["abstract"],
                    "emb": paper_emb,
                })
            except Exception:
                continue

    all_nodes = []
    all_nodes.append({
        "type": "source",
        "id": "source",
        "label": rag.traversal_history["source"]["text"],
        "emb": rag.traversal_history["source"]["emb"],
        "details": "Initial query domain.",
    })
    all_nodes.append({
        "type": "target",
        "id": "target",
        "label": rag.traversal_history["target"]["text"],
        "emb": rag.traversal_history["target"]["emb"],
        "details": "Target query domain.",
    })

    for hop in rag.traversal_history["hops"]:
        h_idx = hop["hop_index"]
        hop_id = f"hop_{h_idx}"
        all_nodes.append({
            "type": "hop",
            "id": hop_id,
            "label": f"Hop {h_idx} Centroid",
            "emb": hop["void_centroid"],
            "details": "Discovered literature void center.",
            "theory": hop["theory"],
        })
        for b_idx, paper in enumerate(hop["boundary_papers"]):
            paper_id = f"paper_{h_idx}_{b_idx}"
            all_nodes.append({
                "type": "boundary",
                "id": paper_id,
                "label": paper["title"],
                "emb": paper["emb"],
                "details": paper["abstract"],
                "hop_index": h_idx,
            })

    for bg_idx, paper in enumerate(bg_papers_data):
        all_nodes.append({
            "type": "background",
            "id": f"bg_{bg_idx}",
            "label": paper["title"],
            "emb": paper["emb"],
            "details": paper["abstract"],
        })

    embeddings = np.array([node["emb"] for node in all_nodes])
    projected = PCA(n_components=3).fit_transform(embeddings)

    G = nx.Graph()
    for node in all_nodes:
        G.add_node(node["id"], **{k: v for k, v in node.items() if k != "id"})

    prev_node_id = "source"
    num_hops = len(rag.traversal_history["hops"])
    for h_idx in range(1, num_hops + 1):
        hop_id = f"hop_{h_idx}"
        if G.has_node(hop_id):
            G.add_edge(prev_node_id, hop_id, link_type="trajectory")
            prev_node_id = hop_id
    G.add_edge(prev_node_id, "target", link_type="trajectory")

    for hop in rag.traversal_history["hops"]:
        h_idx = hop["hop_index"]
        hop_id = f"hop_{h_idx}"
        for b_idx in range(len(hop["boundary_papers"])):
            paper_id = f"paper_{h_idx}_{b_idx}"
            if G.has_node(paper_id):
                G.add_edge(hop_id, paper_id, link_type="boundary")

    paper_nodes = [n for n in all_nodes if n["type"] in ("boundary", "background")]
    if len(paper_nodes) > 1:
        idx_map = {id(n): i for i, n in enumerate(all_nodes)}
        paper_embs = np.array([embeddings[idx_map[id(n)]] for n in paper_nodes])
        norms = np.linalg.norm(paper_embs, axis=1, keepdims=True)
        normalized = paper_embs / (norms + 1e-9)
        sim_matrix = np.dot(normalized, normalized.T)
        for i in range(len(paper_nodes)):
            connections = 0
            for j in np.argsort(sim_matrix[i])[::-1]:
                if i == j:
                    continue
                if sim_matrix[i, j] > 0.55:
                    G.add_edge(paper_nodes[i]["id"], paper_nodes[j]["id"],
                               link_type="semantic", weight=float(sim_matrix[i, j]))
                    connections += 1
                    if connections >= 2:
                        break

    for i, node in enumerate(all_nodes):
        node["x"] = float(projected[i, 0])
        node["y"] = float(projected[i, 1])
        node["z"] = float(projected[i, 2])
        del node["emb"]

    nodes_list = [{"id": n, **d} for n, d in G.nodes(data=True)]
    links_list = [{"source": u, "target": v, **d} for u, v, d in G.edges(data=True)]
    graph_data_json = json.dumps({"nodes": nodes_list, "links": links_list})
    traversal_history_json = json.dumps({
        "source": rag.traversal_history["source"],
        "target": rag.traversal_history["target"],
        "hops": [{"hop_index": h["hop_index"], "theory": h["theory"]}
                 for h in rag.traversal_history["hops"]],
    })

    template_path = Path(__file__).resolve().parent / "legacy_void_viz_template.html"
    template = template_path.read_text(encoding="utf-8")
    html_content = (
        template.replace("GRAPH_DATA_PLACEHOLDER", graph_data_json)
        .replace("TRAVERSAL_HISTORY_PLACEHOLDER", traversal_history_json)
        .replace("GRAND_FRAMEWORK_PLACEHOLDER", json.dumps(grand_theory))
        .replace(
            "VALIDATION_STATUS_PLACEHOLDER",
            json.dumps({"is_valid": is_valid, "text": validation_text}),
        )
    )

    out = Path(output_filepath)
    out.write_text(html_content, encoding="utf-8")
    try:
        webbrowser.open(f"file:///{os.path.abspath(out)}")
    except Exception:
        pass

    print(f"\n[SUCCESS] Legacy visualization saved to: {out.resolve()}")
    return str(out.resolve())
