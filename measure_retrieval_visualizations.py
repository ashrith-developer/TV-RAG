"""
Measure and visualize RAG retrieval + hop trajectory metrics for all 3 pipelines.

Metrics
-------
1. Recall@K  (K = 5, 10, 20, 50) — Dense vs BM25 vs Hybrid (RRF)
2. MRR       — rank of first bridge-relevant paper
3. Hop Coherence Score — mean cosine similarity between consecutive hop theories
4. Path Progression Score — hops move monotonically toward target on source→target axis

Outputs (new folder each run)
-----------------------------
visualization_results/<timestamp>/
  metrics.json
  retrieval_metrics.csv
  hop_metrics.csv
  recall_at_k.png          (3 pipelines × 3 retrieval arms)
  mrr_comparison.png
  hop_scores.png
  summary.md

Run
---
  set GROQ_API_KEY=...
  py measure_retrieval_visualizations.py --quick
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import tda_void_rag as void_legacy_mod
import tda_void_main as void_main_mod
import peris_tda_rag as peris_mod

from compare_three_pipelines import (
    axis_t,
    cosine_sim,
    legacy_void_centroid,
    load_corpora,
)

K_VALUES = [5, 10, 20, 50]
K_MAX = max(K_VALUES)
RETRIEVAL_ARMS = ("dense", "bm25", "hybrid")


# ─────────────────────────────────────────────────────────────────────────────
#  Embeddings & relevance
# ─────────────────────────────────────────────────────────────────────────────

def doc_embedding(rag, doc_id: str) -> np.ndarray:
    idx = rag.doc_id_map.index(doc_id)
    try:
        return rag.index.reconstruct(idx).astype("float64")
    except Exception:
        abstract = rag.doc_store[doc_id].get("abstract", "")
        return rag.encoder.encode([abstract], convert_to_numpy=True)[0].astype("float64")


def axis_frame(rag, source: str, target: str):
    src_emb = rag.encoder.encode([source], convert_to_numpy=True)[0].astype("float64")
    tgt_emb = rag.encoder.encode([target], convert_to_numpy=True)[0].astype("float64")
    axis = tgt_emb - src_emb
    span = float(np.linalg.norm(axis))
    axis_u = axis / (span + 1e-9)
    return src_emb, tgt_emb, axis_u, span


def build_relevant_set(rag, source: str, target: str, t_low: float = 0.15, t_high: float = 0.85) -> set[str]:
    """Bridge-relevant papers: embeddings in the between-band on source→target axis."""
    origin, _, axis_u, span = axis_frame(rag, source, target)
    relevant: set[str] = set()
    for doc_id in rag.doc_id_map:
        emb = doc_embedding(rag, doc_id)
        t = axis_t(emb, origin, axis_u, span)
        if t_low <= t <= t_high:
            relevant.add(doc_id)
    return relevant


def get_retrieval_arms_k50(rag, void_centroid: np.ndarray, source: str, target: str) -> dict[str, list[str]]:
    """Ranked doc-id lists up to K_MAX=50 for each arm."""
    void = void_centroid.astype("float32")
    _, knn_idx = rag.index.search(void, K_MAX)
    dense_ids = [rag.doc_id_map[i] for i in knn_idx[0]]

    bm25_ids: list[str] = []
    if getattr(rag, "_bm25", None) is not None:
        tokens = (source + " " + target).lower().split()
        scores = rag._bm25.get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][:K_MAX]
        bm25_ids = [rag.doc_id_map[i] for i in top_idx]

    src_emb = rag.encoder.encode([source], convert_to_numpy=True).astype("float32")
    tgt_emb = rag.encoder.encode([target], convert_to_numpy=True).astype("float32")
    _, si = rag.index.search(src_emb, K_MAX)
    _, ti = rag.index.search(tgt_emb, K_MAX)
    src_set = {rag.doc_id_map[i] for i in si[0]}
    tgt_set = {rag.doc_id_map[i] for i in ti[0]}
    contra_ids = list(src_set & tgt_set)

    # Hybrid = RRF fusion (same as tda_void_main / peris)
    if bm25_ids or contra_ids:
        fused = void_main_mod.reciprocal_rank_fusion(
            dense_ids, bm25_ids, contra_ids
        )[:K_MAX]
    else:
        fused = dense_ids[:K_MAX]

    return {
        "dense": dense_ids,
        "bm25": bm25_ids,
        "hybrid": fused,
    }


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for d in ranked[:k] if d in relevant)
    return hits / len(relevant)


def mrr_score(ranked: list[str], relevant: set[str]) -> float:
    for rank, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval_arms(
    arms: dict[str, list[str]], relevant: set[str]
) -> dict:
    out: dict = {}
    for arm in RETRIEVAL_ARMS:
        ranked = arms.get(arm) or []
        out[arm] = {
            f"recall@{k}": round(recall_at_k(ranked, relevant, k), 4)
            for k in K_VALUES
        }
        out[arm]["mrr"] = round(mrr_score(ranked, relevant), 4)
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Hop metrics
# ─────────────────────────────────────────────────────────────────────────────

def hop_coherence_score(rag, chain: list[str]) -> float:
    """Mean cosine similarity between consecutive hop texts (higher = more coherent)."""
    texts = [h.strip() for h in chain if h and h.strip()]
    if len(texts) < 2:
        return 0.0
    embs = [rag.encoder.encode([t], convert_to_numpy=True)[0] for t in texts]
    sims = [cosine_sim(embs[i], embs[i + 1]) for i in range(len(embs) - 1)]
    return round(float(np.mean(sims)), 4)


def path_progression_score(rag, chain: list[str], source: str, target: str) -> float:
    """
    How consistently hops move toward the target domain on the source→target axis.
    Combines (1) monotonic step rate and (2) net progress from first to last hop.
    """
    texts = [h.strip() for h in chain if h and h.strip()]
    if len(texts) < 2:
        return 0.0
    origin, _, axis_u, span = axis_frame(rag, source, target)
    ts = []
    for t in texts:
        emb = rag.encoder.encode([t], convert_to_numpy=True)[0]
        ts.append(axis_t(emb, origin, axis_u, span))

    deltas = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    monotonic_rate = sum(1 for d in deltas if d > 0) / len(deltas)
    net_progress = max(0.0, ts[-1] - ts[0])
    score = 0.6 * monotonic_rate + 0.4 * min(net_progress, 1.0)
    return round(float(score), 4)


def void_for_pipeline(rag, pipeline: str, source: str, target: str) -> np.ndarray:
    src = rag.encoder.encode([source], convert_to_numpy=True)[0].astype("float32")
    tgt = rag.encoder.encode([target], convert_to_numpy=True)[0].astype("float32")
    if pipeline == "tda_void_main":
        return rag._radial_fan_scan(src, tgt)
    return legacy_void_centroid(rag, source, target)


def run_hop_chain(rag, pipeline: str, source: str, target: str, hops: int) -> list[str]:
    if pipeline == "tda_void_rag":
        return rag.multi_hop_void_discovery(source, target, hops=hops)
    return rag.multi_hop_synthesis(source, target, hops=hops)


# ─────────────────────────────────────────────────────────────────────────────
#  Plots
# ─────────────────────────────────────────────────────────────────────────────

def plot_recall_at_k(all_results: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    colors = {"dense": "#2563eb", "bm25": "#16a34a", "hybrid": "#dc2626"}
    labels = {"dense": "Dense Retrieval", "bm25": "BM25", "hybrid": "Hybrid (RRF)"}

    for ax, (pipeline, data) in zip(axes, all_results.items()):
        for arm in RETRIEVAL_ARMS:
            recalls = [data["retrieval"][arm][f"recall@{k}"] for k in K_VALUES]
            if not any(recalls) and arm != "dense":
                continue
            ax.plot(K_VALUES, recalls, marker="o", label=labels[arm], color=colors[arm])
        ax.set_title(pipeline.replace("_", " "))
        ax.set_xlabel("K")
        ax.set_ylabel("Recall")
        ax.set_xticks(K_VALUES)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Recall@K — Dense vs BM25 vs Hybrid", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "recall_at_k.png", dpi=150)
    plt.close(fig)


def plot_mrr(all_results: dict, out_dir: Path):
    pipelines = list(all_results.keys())
    x = np.arange(len(pipelines))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, arm in enumerate(RETRIEVAL_ARMS):
        vals = [all_results[p]["retrieval"][arm]["mrr"] for p in pipelines]
        ax.bar(x + i * width, vals, width, label=arm.upper() if arm != "hybrid" else "Hybrid")
    ax.set_xticks(x + width)
    ax.set_xticklabels([p.replace("_", "\n") for p in pipelines], fontsize=8)
    ax.set_ylabel("MRR")
    ax.set_title("Mean Reciprocal Rank (first bridge paper)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "mrr_comparison.png", dpi=150)
    plt.close(fig)


def plot_hop_scores(all_results: dict, out_dir: Path):
    pipelines = list(all_results.keys())
    x = np.arange(len(pipelines))
    width = 0.35
    coherence = [all_results[p]["hop_coherence_score"] for p in pipelines]
    progression = [all_results[p]["path_progression_score"] for p in pipelines]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, coherence, width, label="Hop Coherence", color="#6366f1")
    ax.bar(x + width / 2, progression, width, label="Path Progression", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("_", "\n") for p in pipelines], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Hop Coherence vs Path Progression")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "hop_scores.png", dpi=150)
    plt.close(fig)


def write_csv(all_results: dict, out_dir: Path):
    with open(out_dir / "retrieval_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pipeline", "arm", "mrr"] + [f"recall@{k}" for k in K_VALUES])
        for pipeline, data in all_results.items():
            for arm in RETRIEVAL_ARMS:
                row = data["retrieval"][arm]
                w.writerow(
                    [pipeline, arm, row["mrr"]]
                    + [row[f"recall@{k}"] for k in K_VALUES]
                )

    with open(out_dir / "hop_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pipeline", "hop_coherence_score", "path_progression_score", "hop_count"])
        for pipeline, data in all_results.items():
            w.writerow([
                pipeline,
                data["hop_coherence_score"],
                data["path_progression_score"],
                data["hop_count"],
            ])


def write_summary_md(all_results: dict, relevant_sizes: dict, args, out_dir: Path):
    lines = [
        "# Retrieval & Hop Visualization Metrics\n",
        f"- Source: `{args.source}`",
        f"- Target: `{args.target}`",
        f"- Hops: {args.hops}",
        f"- Docs per corpus: {args.max_docs}",
        f"- Relevance proxy: embeddings in between-band on source→target axis\n",
        "### Relevant papers in corpus\n",
    ]
    for p, n in relevant_sizes.items():
        lines.append(f"- {p}: {n} relevant docs\n")

    lines.append("\n## Files\n")
    lines.append("- `metrics.json` — full numeric dump\n")
    lines.append("- `retrieval_metrics.csv` / `hop_metrics.csv`\n")
    lines.append("- `recall_at_k.png`, `mrr_comparison.png`, `hop_scores.png`\n")

    lines.append("\n## Hop scores\n| Pipeline | Hop Coherence | Path Progression |\n|:---|---:|---:|\n")
    for p, d in all_results.items():
        lines.append(
            f"| {p} | {d['hop_coherence_score']} | {d['path_progression_score']} |\n"
        )

    (out_dir / "summary.md").write_text("".join(lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_pipeline(
    name: str,
    rag,
    source: str,
    target: str,
    hops: int,
    max_docs: int,
) -> dict:
    print(f"\n{'='*60}\nEvaluating: {name}\n{'='*60}")
    load_corpora(rag, max_docs)

    relevant = build_relevant_set(rag, source, target)
    print(f"  Relevant bridge papers in corpus: {len(relevant)}")

    void = void_for_pipeline(rag, name, source, target)
    arms = get_retrieval_arms_k50(rag, void, source, target)
    retrieval = evaluate_retrieval_arms(arms, relevant)

    print("  Running multi-hop chain for hop metrics …")
    chain = run_hop_chain(rag, name, source, target, hops)

    return {
        "relevant_count": len(relevant),
        "retrieval": retrieval,
        "hop_coherence_score": hop_coherence_score(rag, chain),
        "path_progression_score": path_progression_score(rag, chain, source, target),
        "hop_count": len(chain),
        "theoretical_chain": chain,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure Recall@K, MRR, hop coherence, path progression.")
    parser.add_argument("--source", default="quantum computing")
    parser.add_argument("--target", default="human genome mapping")
    parser.add_argument("--hops", type=int, default=3)
    parser.add_argument("--max_docs", type=int, default=10_000)
    parser.add_argument("--quick", action="store_true", help="2000 docs per corpus.")
    args = parser.parse_args()
    if args.quick:
        args.max_docs = 2000

    groq_key = os.environ.get("GROQ_API_KEY", "")
    if not groq_key:
        raise ValueError("Set GROQ_API_KEY (required for multi-hop LLM steps).")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "visualization_results" / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("tda_void_rag", void_legacy_mod.TopologicalVoidRAG(groq_api_key=groq_key)),
        ("tda_void_main", void_main_mod.TopologicalVoidRAG(groq_api_key=groq_key)),
        ("peris_tda_rag", peris_mod.PersistentHomologyVoidRAG(groq_api_key=groq_key)),
    ]

    all_results: dict = {}
    relevant_sizes: dict = {}

    t0 = time.perf_counter()
    for name, rag in configs:
        try:
            res = evaluate_pipeline(name, rag, args.source, args.target, args.hops, args.max_docs)
            relevant_sizes[name] = res.pop("relevant_count")
            chain = res.pop("theoretical_chain")
            all_results[name] = res
            with open(out_dir / f"{name}_chain.json", "w", encoding="utf-8") as f:
                json.dump({"chain": chain}, f, indent=2, ensure_ascii=False)
        except Exception as e:
            import traceback
            traceback.print_exc()
            all_results[name] = {"error": str(e)}

    elapsed = round(time.perf_counter() - t0, 1)

    payload = {
        "config": {
            "source": args.source,
            "target": args.target,
            "hops": args.hops,
            "max_docs_per_corpus": args.max_docs,
            "k_values": K_VALUES,
            "elapsed_sec": elapsed,
        },
        "relevant_counts": relevant_sizes,
        "pipelines": all_results,
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    ok = {k: v for k, v in all_results.items() if "retrieval" in v}
    if ok:
        write_csv(ok, out_dir)
        plot_recall_at_k(ok, out_dir)
        plot_mrr(ok, out_dir)
        plot_hop_scores(ok, out_dir)
        write_summary_md(ok, relevant_sizes, args, out_dir)

    print(f"\nDone in {elapsed}s. Results saved to:\n  {out_dir}")
