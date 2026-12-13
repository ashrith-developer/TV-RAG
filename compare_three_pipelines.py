"""
Benchmark tda_void_rag.py vs tda_void_main.py vs peris_tda_rag.py.

Metric families (all three pipelines):
  1. Retrieval quality (proxy labels: papers in source→target between-band)
  2. Generation quality (faithfulness, hallucination, coherence, specificity, completeness)
  3. Cross-domain bridge (novelty, symmetry, continuity, hop drift, novelty-gate pass rate)
  4. Validation / plausibility (verdict, contradiction hits, steelman length proxy)
  7. End-to-end leaderboard table + composite score

Outputs: benchmark_results/<timestamp>/summary.md, summary.json, metrics.json, *_output.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import tda_void_rag as void_legacy_mod
import tda_void_main as void_main_mod
import peris_tda_rag as peris_mod

MANDATORY_CORPORA = [
    "arxiv-metadata-oai-snapshot.json",
    "pubmed-metadata-oai-snapshot.json",
]

SCI_TERMS = re.compile(
    r"\b(?:algorithm|theorem|matrix|quantum|genome|protein|topology|"
    r"homology|embedding|mechanism|hypothesis|framework|model|"
    r"optimization|simulation|entropy|betti|persistence|slerp)\b",
    re.I,
)


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def axis_t(point: np.ndarray, origin: np.ndarray, axis_unit: np.ndarray, span: float) -> float:
    return float(np.dot(point.astype("float64") - origin, axis_unit) / (span + 1e-9))


def load_corpora(rag, docs_per_corpus: int) -> float:
    t0 = time.perf_counter()
    for corpus in MANDATORY_CORPORA:
        path = ROOT / corpus
        if not path.exists():
            raise FileNotFoundError(f"Missing required dataset: {path}")
        print(f"  Loading {corpus} ({docs_per_corpus} docs) …")
        rag.build_topology(str(path), max_docs=docs_per_corpus)
    return time.perf_counter() - t0


def normalize_verdict(verdict: str) -> str:
    v = (verdict or "").strip().upper()
    if "IMPLAUSIBLE" in v:
        return "IMPLAUSIBLE"
    if "PLAUSIBLE" in v:
        return "PLAUSIBLE"
    return v or "UNKNOWN"


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / (len(a | b) + 1e-9)


def get_retrieval_arms(rag, void_centroid: np.ndarray, source: str, target: str, top_k: int = 6) -> dict:
    """Extract dense / BM25 / contrastive ranked doc-id lists (main & peris style)."""
    _, knn_idx = rag.index.search(void_centroid.astype("float32"), top_k * 2)
    dense_ids = [rag.doc_id_map[i] for i in knn_idx[0]]

    bm25_ids: list[str] = []
    if getattr(rag, "_bm25", None) is not None:
        tokens = (source + " " + target).lower().split()
        scores = rag._bm25.get_scores(tokens)
        top_idx = np.argsort(scores)[::-1][: top_k * 2]
        bm25_ids = [rag.doc_id_map[i] for i in top_idx]

    src_emb = rag.encoder.encode([source], convert_to_numpy=True).astype("float32")
    tgt_emb = rag.encoder.encode([target], convert_to_numpy=True).astype("float32")
    _, si = rag.index.search(src_emb, top_k * 4)
    _, ti = rag.index.search(tgt_emb, top_k * 4)
    src_set = {rag.doc_id_map[i] for i in si[0]}
    tgt_set = {rag.doc_id_map[i] for i in ti[0]}
    contra_ids = list(src_set & tgt_set)[: top_k * 2]

    if hasattr(void_main_mod, "reciprocal_rank_fusion"):
        fused_ids = void_main_mod.reciprocal_rank_fusion(dense_ids, bm25_ids, contra_ids)
    else:
        seen, fused_ids = set(), []
        for d in dense_ids + bm25_ids + contra_ids:
            if d not in seen:
                seen.add(d)
                fused_ids.append(d)

    return {
        "dense": dense_ids[:top_k],
        "bm25": bm25_ids[:top_k],
        "contrastive": contra_ids[:top_k],
        "fused": fused_ids[:top_k],
    }


def legacy_void_centroid(rag, source: str, target: str, resolution: int = 20) -> np.ndarray:
    source_emb = rag.encoder.encode([source], convert_to_numpy=True)[0]
    target_emb = rag.encoder.encode([target], convert_to_numpy=True)[0]
    delta = target_emb - source_emb
    step = delta / (resolution + 1)
    best_pt, best_sparse = None, -1.0
    for i in range(1, resolution + 1):
        pt = np.array([source_emb + step * i], dtype="float32")
        dists, _ = rag.index.search(pt, 1)
        if float(dists[0, 0]) > best_sparse:
            best_sparse = float(dists[0, 0])
            best_pt = pt
    return best_pt


def papers_to_ids(rag, papers: list[dict]) -> list[str]:
    title_to_id = {v["title"]: k for k, v in rag.doc_store.items()}
    ids = []
    for p in papers:
        tid = title_to_id.get(p.get("title", ""))
        if tid:
            ids.append(tid)
    return ids


# ─────────────────────────────────────────────────────────────────────────────
#  Metric family 1 — Retrieval
# ─────────────────────────────────────────────────────────────────────────────

def metric_retrieval(
    rag,
    retrieved_ids: list[str],
    arms: dict[str, list[str]],
    source: str,
    target: str,
    k: int = 6,
) -> dict:
    src_emb = rag.encoder.encode([source], convert_to_numpy=True)[0]
    tgt_emb = rag.encoder.encode([target], convert_to_numpy=True)[0]
    axis = tgt_emb - src_emb
    span = float(np.linalg.norm(axis))
    axis_u = axis / (span + 1e-9)
    origin = src_emb.astype("float64")

    def relevance(doc_id: str) -> int:
        idx = rag.doc_id_map.index(doc_id) if doc_id in rag.doc_id_map else -1
        if idx < 0:
            return 0
        emb = rag.index.reconstruct(idx) if hasattr(rag.index, "reconstruct") else None
        if emb is None:
            # fallback: encode abstract
            ab = rag.doc_store[doc_id].get("abstract", "")
            emb = rag.encoder.encode([ab], convert_to_numpy=True)[0]
        t = axis_t(emb, origin, axis_u, span)
        return 1 if 0.15 <= t <= 0.85 else 0

    rel = [relevance(d) for d in retrieved_ids[:k]]
    n = max(len(rel), 1)

    # rank of first relevant
    rr = 0.0
    for i, r in enumerate(rel, start=1):
        if r:
            rr = 1.0 / i
            break

    # nDCG@k (binary relevance)
    dcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(rel))
    ideal = sorted(rel, reverse=True)
    idcg = sum((2**r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
    ndcg = dcg / (idcg + 1e-9)

    between_scores = []
    for doc_id in retrieved_ids[:k]:
        idx = rag.doc_id_map.index(doc_id)
        try:
            emb = rag.index.reconstruct(idx)
        except Exception:
            emb = rag.encoder.encode(
                [rag.doc_store[doc_id].get("abstract", "")], convert_to_numpy=True
            )[0]
        between_scores.append(axis_t(emb, origin, axis_u, span))

    titles = [rag.doc_store[d]["title"] for d in retrieved_ids[:k] if d in rag.doc_store]
    vocab = set(" ".join(titles).lower().split())

    return {
        "recall_at_k": round(sum(rel) / n, 4),
        "precision_at_k": round(sum(rel) / n, 4),
        "hit_rate_at_k": float(any(rel)),
        "mrr": round(rr, 4),
        "ndcg_at_k": round(ndcg, 4),
        "coverage_unique_terms": len(vocab),
        "boundary_relevance_mean_t": round(float(np.mean(between_scores)) if between_scores else 0.0, 4),
        "retriever_agreement_dense_bm25": round(jaccard(set(arms["dense"]), set(arms["bm25"])), 4),
        "retriever_agreement_dense_contrastive": round(
            jaccard(set(arms["dense"]), set(arms["contrastive"])), 4
        ),
        "retriever_agreement_bm25_contrastive": round(
            jaccard(set(arms["bm25"]), set(arms["contrastive"])), 4
        ),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Metric family 2 — Generation
# ─────────────────────────────────────────────────────────────────────────────

def metric_generation(
    rag,
    framework: str,
    chain: list[str],
    boundary_papers: list[dict],
    use_llm_judge: bool = False,
    groq_client=None,
) -> dict:
    boundaries_text = "\n".join(
        f"{p.get('title', '')} {p.get('abstract', '')[:500]}" for p in boundary_papers
    )
    b_emb = rag.encoder.encode([boundaries_text], convert_to_numpy=True)[0]

    sentences = [s.strip() for s in re.split(r"[.!?]\s+", framework) if len(s.strip()) > 20]
    if not sentences:
        sentences = [framework[:400]]

    sims = []
    for sent in sentences[:25]:
        s_emb = rag.encoder.encode([sent], convert_to_numpy=True)[0]
        sims.append(cosine_sim(s_emb, b_emb))
    faithfulness = float(np.mean(sims)) if sims else 0.0
    grounded_frac = sum(1 for s in sims if s >= 0.25) / max(len(sims), 1)
    hallucination_rate = round(1.0 - grounded_frac, 4)

    hop_embs = [
        rag.encoder.encode([h], convert_to_numpy=True)[0] for h in chain if h.strip()
    ]
    coherence = 0.0
    if len(hop_embs) >= 2:
        hop_sims = [cosine_sim(hop_embs[i], hop_embs[i + 1]) for i in range(len(hop_embs) - 1)]
        coherence = float(np.mean(hop_sims))

    words = framework.split()
    specificity = len(SCI_TERMS.findall(framework)) / max(len(words), 1)
    completeness = len(words)

    out = {
        "faithfulness_mean_cosine": round(faithfulness, 4),
        "hallucination_rate": hallucination_rate,
        "coherence_hop_cosine": round(coherence, 4),
        "specificity_term_density": round(specificity, 4),
        "completeness_word_count": completeness,
    }

    if use_llm_judge and groq_client is not None:
        prompt = f"""Score the theory (1-5) on grounding in these boundary papers only.
Boundary:
{boundaries_text[:2000]}

Theory:
{framework[:1500]}

Reply JSON only: {{"faithfulness": <1-5>, "coherence": <1-5>, "specificity": <1-5>}}"""
        try:
            resp = groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant",
                temperature=0.0,
                max_tokens=80,
            ).choices[0].message.content.strip()
            judged = json.loads(resp.replace("```json", "").replace("```", ""))
            out["llm_faithfulness_1_5"] = judged.get("faithfulness")
            out["llm_coherence_1_5"] = judged.get("coherence")
            out["llm_specificity_1_5"] = judged.get("specificity")
        except Exception as e:
            out["llm_judge_error"] = str(e)

    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Metric family 3 — Cross-domain bridge
# ─────────────────────────────────────────────────────────────────────────────

def metric_bridge(
    rag,
    framework: str,
    chain: list[str],
    source: str,
    target: str,
    hops: int,
) -> dict:
    t_emb = rag.encoder.encode([framework], convert_to_numpy=True)[0]
    s_emb = rag.encoder.encode([source], convert_to_numpy=True)[0]
    tgt_emb = rag.encoder.encode([target], convert_to_numpy=True)[0]

    dists, _ = rag.index.search(np.array([t_emb], dtype="float32"), 1)
    novelty = float(dists[0, 0])
    symmetry_error = abs(cosine_sim(t_emb, s_emb) - cosine_sim(t_emb, tgt_emb))

    hop_embs = [
        rag.encoder.encode([h], convert_to_numpy=True)[0] for h in chain if h.strip()
    ]
    continuity = 0.0
    if len(hop_embs) >= 2:
        continuity = float(np.mean([cosine_sim(hop_embs[i], hop_embs[i + 1]) for i in range(len(hop_embs) - 1)]))

    # drift from ideal SLERP schedule between source and target
    drifts = []
    axis = tgt_emb - s_emb
    span = float(np.linalg.norm(axis))
    axis_u = axis / (span + 1e-9)
    for i, h_emb in enumerate(hop_embs, start=1):
        t_ideal = i / (hops + 1)
        ideal = s_emb + axis * t_ideal
        drifts.append(float(np.linalg.norm(h_emb - ideal)))
    hop_drift_mean = float(np.mean(drifts)) if drifts else 0.0

    novelty_pass = 0
    threshold = getattr(rag, "novelty_threshold", 1.2)
    for h in chain:
        h_emb = rag.encoder.encode([h], convert_to_numpy=True)[0]
        d, _ = rag.index.search(np.array([h_emb], dtype="float32"), 1)
        if float(d[0, 0]) > threshold:
            novelty_pass += 1
    novelty_gate_pass_rate = novelty_pass / max(len(chain), 1)

    return {
        "novelty_l2_distance": round(novelty, 4),
        "symmetry_error": round(symmetry_error, 4),
        "bridge_continuity": round(continuity, 4),
        "hop_drift_mean": round(hop_drift_mean, 4),
        "novelty_gate_pass_rate": round(novelty_gate_pass_rate, 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Metric family 4 — Validation
# ─────────────────────────────────────────────────────────────────────────────

def metric_validation(
    rag,
    result: dict,
    framework: str,
    source: str,
    target: str,
) -> dict:
    validation = result.get("validation", {})
    verdict = normalize_verdict(validation.get("verdict", ""))
    contra_titles = validation.get("contradicting_papers") or []

    # Re-query contradiction pool (same logic as adversarial_validate)
    contra_query = f"limitations failures physical impossibility connecting {source} {target}"
    contra_emb = rag.encoder.encode([contra_query], convert_to_numpy=True).astype("float32")
    dists, idxs = rag.index.search(contra_emb, 3)
    hits = [
        float(d)
        for d, idx in zip(dists[0], idxs[0])
        if d < 1.5 and rag.doc_id_map[idx] in rag.doc_store
    ]

    steelman_len = len(validation.get("steelman", "") or validation.get("reasoning", "") or "")

    return {
        "verdict": verdict,
        "contradiction_hit_count": len(hits),
        "contradiction_hit_rate": float(len(hits) > 0),
        "min_contradiction_distance": round(min(hits), 4) if hits else None,
        "contradicting_paper_count_reported": len(contra_titles),
        "steelman_or_reasoning_chars": steelman_len,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  Metric family 7 — End-to-end composite
# ─────────────────────────────────────────────────────────────────────────────

def composite_score(m: dict) -> float:
    """Higher = better (heuristic leaderboard)."""
    plausible = 2.0 if m.get("verdict") == "PLAUSIBLE" else 0.0
    return (
        plausible
        + m.get("novelty_l2_distance", 0) * 0.5
        - m.get("symmetry_error", 0) * 2.0
        + m.get("faithfulness_mean_cosine", 0) * 1.5
        - m.get("hallucination_rate", 0) * 1.5
        + m.get("ndcg_at_k", 0) * 0.5
        + m.get("novelty_gate_pass_rate", 0) * 0.5
        - m.get("hop_drift_mean", 0) * 0.05
    )


def estimate_token_cost(framework: str, chain: list[str]) -> int:
    text = framework + "\n".join(chain)
    return int(len(text.split()) * 1.35)


# ─────────────────────────────────────────────────────────────────────────────
#  Pipeline runners
# ─────────────────────────────────────────────────────────────────────────────

def run_legacy(rag, source: str, target: str, hops: int) -> dict:
    void = legacy_void_centroid(rag, source, target)
    boundary = rag.discover_topological_void(source, target)
    chain = rag.multi_hop_void_discovery(source, target, hops=hops)
    framework = rag.synthesize_chain_into_framework(source, target, chain)
    passed = rag.falsification_check(framework, source, target)
    return {
        "theoretical_chain": chain,
        "grand_framework": framework,
        "boundary_papers": boundary,
        "void_centroid": void,
        "validation": {
            "verdict": "PLAUSIBLE" if passed else "IMPLAUSIBLE",
            "reasoning": "Legacy falsification_check.",
            "contradicting_papers": [],
        },
    }


def run_main(rag, source: str, target: str, hops: int) -> dict:
    return rag.run(source, target, hops=hops)


def run_peris(rag, source: str, target: str, hops: int) -> dict:
    return rag.run(source, target, hops=hops)


def collect_metrics(
    rag,
    pipeline: str,
    result: dict,
    source: str,
    target: str,
    hops: int,
    index_sec: float,
    run_sec: float,
    use_llm_judge: bool,
    groq_client,
) -> dict:
    framework = result.get("grand_framework", "")
    chain = result.get("theoretical_chain", [])
    boundary = result.get("boundary_papers", [])

    src_emb = rag.encoder.encode([source], convert_to_numpy=True)[0]
    tgt_emb = rag.encoder.encode([target], convert_to_numpy=True)[0]

    if "void_centroid" in result:
        void = result["void_centroid"]
    elif pipeline == "tda_void_main":
        void = rag._radial_fan_scan(src_emb, tgt_emb)
    elif pipeline == "peris_tda_rag":
        void = legacy_void_centroid(rag, source, target)
    else:
        void = legacy_void_centroid(rag, source, target)

    if boundary and isinstance(boundary[0], str):
        title_set = set(boundary)
        papers = [p for p in rag.doc_store.values() if p.get("title") in title_set]
    else:
        papers = boundary

    retrieved_ids = papers_to_ids(rag, papers) if papers else []
    arms = get_retrieval_arms(rag, void, source, target, top_k=6)
    if not retrieved_ids:
        retrieved_ids = arms["fused"]

    m1 = metric_retrieval(rag, retrieved_ids, arms, source, target, k=6)
    m2 = metric_generation(rag, framework, chain, papers, use_llm_judge, groq_client)
    m3 = metric_bridge(rag, framework, chain, source, target, hops)
    m4 = metric_validation(rag, result, framework, source, target)

    row = {
        "pipeline": pipeline,
        "index_sec": round(index_sec, 1),
        "run_sec": round(run_sec, 1),
        "total_sec": round(index_sec + run_sec, 1),
        "estimated_tokens": estimate_token_cost(framework, chain),
        **{f"retrieval_{k}": v for k, v in m1.items()},
        **{f"generation_{k}": v for k, v in m2.items()},
        **{f"bridge_{k}": v for k, v in m3.items()},
        **{f"validation_{k}": v for k, v in m4.items()},
    }
    row["verdict"] = m4["verdict"]
    row["composite_score"] = round(composite_score({
        "verdict": m4["verdict"],
        "novelty_l2_distance": m3["novelty_l2_distance"],
        "symmetry_error": m3["symmetry_error"],
        "faithfulness_mean_cosine": m2["faithfulness_mean_cosine"],
        "hallucination_rate": m2["hallucination_rate"],
        "ndcg_at_k": m1["ndcg_at_k"],
        "novelty_gate_pass_rate": m3["novelty_gate_pass_rate"],
        "hop_drift_mean": m3["hop_drift_mean"],
    }), 4)
    return row


def benchmark_one(
    name: str,
    rag,
    source: str,
    target: str,
    hops: int,
    max_docs: int,
    runner,
    use_llm_judge: bool,
    groq_client,
) -> dict:
    print(f"\n{'='*60}\nRunning: {name}\n{'='*60}")
    index_sec = load_corpora(rag, max_docs)
    t0 = time.perf_counter()
    result = runner(rag, source, target, hops)
    run_sec = time.perf_counter() - t0
    metrics = collect_metrics(
        rag, name, result, source, target, hops, index_sec, run_sec, use_llm_judge, groq_client
    )
    return {"metrics": metrics, "result": result}


def write_summary_md(rows: list[dict], args, out_dir: Path) -> str:
    ranked = sorted(rows, key=lambda r: r.get("composite_score", -999), reverse=True)
    lines = [
        "# Pipeline benchmark (metrics 1, 2, 3, 4, 7)\n",
        f"- Source: `{args.source}`",
        f"- Target: `{args.target}`",
        f"- Hops: {args.hops}",
        f"- Docs per corpus: {args.max_docs}\n",
        "## 7) End-to-end leaderboard\n",
        "| Rank | Pipeline | Verdict | Composite | Time(s) | Tokens(est) |",
        "|:---:|:---|:---|---:|---:|---:|",
    ]
    for i, r in enumerate(ranked, 1):
        lines.append(
            f"| {i} | **{r['pipeline']}** | {r.get('verdict','?')} | "
            f"{r.get('composite_score',0):.4f} | {r.get('total_sec',0)} | {r.get('estimated_tokens',0)} |"
        )

    def section(title: str, prefix: str, keys: list[str]):
        lines.append(f"\n## {title}\n")
        hdr = "| Pipeline | " + " | ".join(keys) + " |"
        sep = "|:---|" + "|".join([":---:" for _ in keys]) + "|"
        lines.append(hdr)
        lines.append(sep)
        for r in ranked:
            vals = " | ".join(str(r.get(f"{prefix}_{k}", r.get(k, "-"))) for k in keys)
            lines.append(f"| {r['pipeline']} | {vals} |")

    section(
        "1) Retrieval",
        "retrieval",
        ["recall_at_k", "precision_at_k", "hit_rate_at_k", "mrr", "ndcg_at_k", "boundary_relevance_mean_t"],
    )
    section(
        "2) Generation",
        "generation",
        ["faithfulness_mean_cosine", "hallucination_rate", "coherence_hop_cosine", "specificity_term_density", "completeness_word_count"],
    )
    section(
        "3) Bridge",
        "bridge",
        ["novelty_l2_distance", "symmetry_error", "bridge_continuity", "hop_drift_mean", "novelty_gate_pass_rate"],
    )
    section(
        "4) Validation",
        "validation",
        ["verdict", "contradiction_hit_count", "contradiction_hit_rate", "contradicting_paper_count_reported"],
    )

    if ranked:
        lines.append(f"\n**Suggested winner:** `{ranked[0]['pipeline']}`\n")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full multi-metric benchmark for 3 TDA RAG pipelines.")
    parser.add_argument("--source", default="quantum computing")
    parser.add_argument("--target", default="human genome mapping")
    parser.add_argument("--hops", type=int, default=3)
    parser.add_argument("--max_docs", type=int, default=10_000)
    parser.add_argument("--quick", action="store_true", help="Use 2000 docs per corpus.")
    parser.add_argument("--llm-judge", action="store_true", help="Add Groq 1-5 scores for generation quality.")
    args = parser.parse_args()
    if args.quick:
        args.max_docs = 2000

    groq_key = os.environ.get("GROQ_API_KEY", "")
    if not groq_key:
        raise ValueError("Set GROQ_API_KEY before running the benchmark.")

    groq_client = None
    if args.llm_judge:
        from groq import Groq
        groq_client = Groq(api_key=groq_key)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "benchmark_results" / ts
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("tda_void_rag", void_legacy_mod.TopologicalVoidRAG(groq_api_key=groq_key), run_legacy),
        ("tda_void_main", void_main_mod.TopologicalVoidRAG(groq_api_key=groq_key), run_main),
        ("peris_tda_rag", peris_mod.PersistentHomologyVoidRAG(groq_api_key=groq_key), run_peris),
    ]

    all_metrics: list[dict] = []
    for name, rag, runner in configs:
        try:
            out = benchmark_one(
                name, rag, args.source, args.target, args.hops,
                args.max_docs, runner, args.llm_judge, groq_client,
            )
            all_metrics.append(out["metrics"])
            with open(out_dir / f"{name}_output.json", "w", encoding="utf-8") as f:
                json.dump(out["result"], f, ensure_ascii=False, indent=2)
        except Exception as e:
            import traceback
            traceback.print_exc()
            all_metrics.append({"pipeline": name, "verdict": "ERROR", "error": str(e), "composite_score": -999})

    md = write_summary_md(all_metrics, args, out_dir)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"config": vars(args), "metrics": all_metrics}, f, indent=2)

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)
    print(md)
    print(f"\nSaved to: {out_dir}")
