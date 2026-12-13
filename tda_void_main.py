"""
Topological Void RAG — Final Architecture
==========================================

Stage 1  Corpus indexing       FAISS flat L2  +  BM25 (optional)
Stage 2  Void discovery        Radial fan scan — N=16 SLERP rays, finds
                                sparsest point across a cone of trajectories
Stage 3  Boundary retrieval    Dense KNN  +  BM25  +  Contrastive probe,
                                fused via Reciprocal Rank Fusion
Stage 4  Closed-loop synthesis SLERP sub-arc per hop, novelty gate rejects
                                theories that land inside existing clusters,
                                momentum re-anchoring after each hop
Stage 5  Adversarial validation Steelman round then single strict judge;
                                returns a plausibility verdict + reasoning

Install:
    pip install faiss-cpu sentence-transformers groq tqdm rank-bm25
"""

from __future__ import annotations

import json
import math
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from groq import Groq
from collections import defaultdict
from typing import Optional

try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False


# ──────────────────────────────────────────────────────────────
#  Utilities
# ──────────────────────────────────────────────────────────────

def slerp(t: float, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Spherical linear interpolation on the unit hypersphere."""
    low_n  = low  / (np.linalg.norm(low)  + 1e-9)
    high_n = high / (np.linalg.norm(high) + 1e-9)
    dot    = float(np.clip(np.dot(low_n, high_n), -1.0, 1.0))
    omega  = math.acos(dot)
    so     = math.sin(omega)
    if so < 1e-6:
        return (1.0 - t) * low + t * high
    return (math.sin((1.0 - t) * omega) / so) * low \
         + (math.sin(t * omega)         / so) * high


def reciprocal_rank_fusion(*ranked_lists: list[str], k: int = 60) -> list[str]:
    """Merge N ranked doc-id lists into one via RRF."""
    scores: dict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


# ──────────────────────────────────────────────────────────────
#  Main class
# ──────────────────────────────────────────────────────────────

class TopologicalVoidRAG:
    """
    Discovers 'literature voids' — regions of the embedding space with
    no existing research — between two scientific domains, then
    synthesises the missing theoretical bridge via multi-hop LLM reasoning.
    """

    def __init__(
        self,
        groq_api_key: str,
        embedding_model: str = "all-MiniLM-L6-v2",
        n_rays: int = 16,
        ray_steps: int = 20,
        novelty_threshold: float = 1.2,
    ):
        self.encoder           = SentenceTransformer(embedding_model)
        self.dim               = self.encoder.get_sentence_embedding_dimension()
        self.n_rays            = n_rays
        self.ray_steps         = ray_steps
        self.novelty_threshold = novelty_threshold
        self.groq              = Groq(api_key=groq_api_key)

        # ── Stage 1: indices ──────────────────────────────────
        self.index      = faiss.IndexFlatL2(self.dim)   # exact L2, used everywhere
        self._bm25: Optional[object] = None             # built after ingestion

        # Document store
        self.doc_store:     dict[str, dict]   = {}   # id  → {title, abstract}
        self.doc_id_map:    list[str]          = []   # position → id
        self._bm25_tokens:  list[list[str]]    = []   # tokenised abstracts for BM25

    # ──────────────────────────────────────────────────────────
    #  Stage 1 — Corpus ingestion
    # ──────────────────────────────────────────────────────────

    def _stream_jsonl(self, filepath: str, max_docs: Optional[int]):
        with open(filepath, "r", encoding="utf-8") as f:
            count = 0
            for line in f:
                if max_docs is not None and count >= max_docs:
                    break
                try:
                    yield json.loads(line.strip())
                    count += 1
                except json.JSONDecodeError:
                    continue

    def build_topology(self, filepath: str, max_docs: int = 10_000):
        """
        Ingest a JSONL corpus (arxiv format) into FAISS + BM25.
        Each line must have keys: id, title, abstract.
        """
        print(f"[Stage 1] Indexing {max_docs} papers …")
        abstracts: list[str] = []

        for paper in tqdm(self._stream_jsonl(filepath, max_docs),
                          desc="Ingesting", total=max_docs):
            doc_id = paper.get("id", str(len(self.doc_id_map)))
            self.doc_store[doc_id] = {
                "title":    paper.get("title",    ""),
                "abstract": paper.get("abstract", ""),
            }
            abstract = paper.get("abstract", "")
            abstracts.append(abstract)
            self.doc_id_map.append(doc_id)
            self._bm25_tokens.append(abstract.lower().split())

        print("  Encoding …")
        emb = self.encoder.encode(
            abstracts, convert_to_numpy=True, show_progress_bar=True
        ).astype("float32")
        self.index.add(emb)

        if HAS_BM25:
            self._bm25 = BM25Okapi(self._bm25_tokens)
            print("  BM25 index ready.")
        else:
            print("  BM25 unavailable — install rank-bm25 for hybrid retrieval.")

        print(f"  {len(self.doc_id_map)} documents indexed.\n")

    # ──────────────────────────────────────────────────────────
    #  Stage 2 — Radial fan void scan
    # ──────────────────────────────────────────────────────────

    def _radial_fan_scan(
        self,
        source_emb: np.ndarray,
        target_emb: np.ndarray,
    ) -> np.ndarray:
        """
        Cast n_rays SLERP rays fanned around the source→target axis.
        Each ray is deflected by a random orthogonal perturbation (≤15°),
        sampling a cone of trajectories rather than a single straight line.
        Returns the sparsest point found (shape: (1, dim)).
        """
        best_void    = None
        best_sparse  = -1.0
        rng          = np.random.default_rng(42)

        for _ in range(self.n_rays):
            # Random perturbation orthogonal to the main axis
            perturb   = rng.standard_normal(self.dim).astype("float32")
            axis      = (target_emb - source_emb)
            axis     /= (np.linalg.norm(axis) + 1e-9)
            perturb  -= np.dot(perturb, axis) * axis
            perturb  /= (np.linalg.norm(perturb) + 1e-9)

            angle    = rng.uniform(0.0, 0.26)          # up to ~15°
            t_target = (math.cos(angle) * target_emb
                        + math.sin(angle) * perturb * np.linalg.norm(target_emb))

            for step in range(1, self.ray_steps + 1):
                t        = step / (self.ray_steps + 1)
                pt       = slerp(t, source_emb, t_target).astype("float32")
                dists, _ = self.index.search(pt[np.newaxis, :], 1)
                sparsity = float(dists[0, 0])
                if sparsity > best_sparse:
                    best_sparse = sparsity
                    best_void   = pt[np.newaxis, :]

        print(f"  Void found — sparsity metric: {best_sparse:.4f}")
        return best_void

    # ──────────────────────────────────────────────────────────
    #  Stage 3 — Multi-strategy boundary retrieval
    # ──────────────────────────────────────────────────────────

    def _retrieve_boundary(
        self,
        void_centroid: np.ndarray,
        source: str,
        target: str,
        top_k: int = 6,
    ) -> list[dict]:
        """
        Three retrieval arms fused via RRF:
          1. Dense KNN — nearest neighbours of the void centroid
          2. BM25      — keyword match on source + target labels
          3. Contrastive probe — papers close to BOTH source and target
        """
        # Arm 1: dense KNN
        _, knn_idx   = self.index.search(void_centroid, top_k * 2)
        dense_ids    = [self.doc_id_map[i] for i in knn_idx[0]]

        # Arm 2: BM25
        bm25_ids: list[str] = []
        if self._bm25 is not None:
            tokens      = (source + " " + target).lower().split()
            scores      = self._bm25.get_scores(tokens)
            top_idx     = np.argsort(scores)[::-1][: top_k * 2]
            bm25_ids    = [self.doc_id_map[i] for i in top_idx]

        # Arm 3: contrastive probe
        src_emb      = self.encoder.encode([source], convert_to_numpy=True).astype("float32")
        tgt_emb      = self.encoder.encode([target], convert_to_numpy=True).astype("float32")
        _, src_idx   = self.index.search(src_emb, top_k * 4)
        _, tgt_idx   = self.index.search(tgt_emb, top_k * 4)
        src_set      = {self.doc_id_map[i] for i in src_idx[0]}
        tgt_set      = {self.doc_id_map[i] for i in tgt_idx[0]}
        contra_ids   = list(src_set & tgt_set)[: top_k * 2]

        # Fuse
        fused = reciprocal_rank_fusion(dense_ids, bm25_ids, contra_ids)
        return [self.doc_store[d] for d in fused[:top_k] if d in self.doc_store]

    # ──────────────────────────────────────────────────────────
    #  Stage 4 — Closed-loop multi-hop synthesis
    # ──────────────────────────────────────────────────────────

    def _is_novel(self, embedding: np.ndarray) -> bool:
        """Return True if the embedding is outside all existing clusters."""
        dists, _ = self.index.search(embedding[np.newaxis, :].astype("float32"), 1)
        return float(dists[0, 0]) > self.novelty_threshold

    def _generate_hop(
        self,
        source: str,
        target: str,
        hop: int,
        total_hops: int,
        boundary_papers: list[dict],
        previous_theory: str,
        max_retries: int = 2,
    ) -> str:
        """
        Generate one intermediate theory with novelty gating.
        Resamples at higher temperature if the output is too close
        to existing literature.
        """
        context = "\n".join(f"- {p['title']}" for p in boundary_papers)
        prompt  = f"""You are a visionary theoretical scientist performing multi-hop reasoning.

Trajectory: bridge '{source}' → '{target}'.
Current hop: {hop} / {total_hops}.

Boundary papers surrounding this void in the literature:
{context}

Previous stepping stone: {previous_theory}

Synthesise ONE concise novel intermediate theory for this specific hop.
Focus only on this stepping stone. Be mechanistically specific."""

        temperature = 0.6
        theory      = ""
        for attempt in range(max_retries + 1):
            try:
                theory = self.groq.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama-3.1-8b-instant",
                    temperature=temperature,
                    max_tokens=200,
                ).choices[0].message.content.strip()

                theory_emb = self.encoder.encode([theory], convert_to_numpy=True)[0]
                if self._is_novel(theory_emb):
                    return theory

                print(f"  [Novelty gate] Hop {hop} attempt {attempt + 1} "
                      f"too close to existing literature — resampling …")
                temperature = min(temperature + 0.15, 1.0)

            except Exception as e:
                print(f"  [LLM error] hop {hop}: {e}")
                break

        return theory   # best effort if gate never passed

    def multi_hop_synthesis(
        self,
        source: str,
        target: str,
        hops: int = 3,
        momentum: float = 0.35,
    ) -> list[str]:
        """
        Traverse the latent space in `hops` steps.

        Each hop:
          1. Computes a SLERP sub-arc between current position and target.
          2. Finds the sparsest point on that sub-arc.
          3. Retrieves boundary papers via Stage 3.
          4. Generates a theory (with novelty gating).
          5. Re-anchors: momentum-blends current position with the new theory.
        """
        src_emb     = self.encoder.encode([source], convert_to_numpy=True)[0].astype("float32")
        tgt_emb     = self.encoder.encode([target], convert_to_numpy=True)[0].astype("float32")
        current_pos = src_emb.copy()
        chain:  list[str] = []
        prev_theory = "None (start of journey)."

        print(f"[Stage 4] Multi-hop synthesis — {hops} hops …")

        for h in range(1, hops + 1):
            print(f"\n  ── Hop {h}/{hops} ──")

            # SLERP sub-arc for this hop
            remaining    = hops - h + 2
            t_step       = 1.0 / remaining
            arc_start    = slerp(t_step * 0.5, current_pos, tgt_emb)
            arc_end      = slerp(min(t_step * 1.5, 1.0), current_pos, tgt_emb)

            # Sparsest point on this arc
            best_sparse  = -1.0
            hop_centroid = None
            for m in range(11):
                pt       = slerp(m / 10, arc_start, arc_end).astype("float32")
                dists, _ = self.index.search(pt[np.newaxis, :], 1)
                if float(dists[0, 0]) > best_sparse:
                    best_sparse  = float(dists[0, 0])
                    hop_centroid = pt[np.newaxis, :]

            boundary = self._retrieve_boundary(hop_centroid, source, target, top_k=4)
            theory   = self._generate_hop(source, target, h, hops, boundary, prev_theory)

            print(f"  [Hop {h}] {theory[:120]} …")
            chain.append(theory)
            prev_theory = theory

            # Momentum re-anchor
            theory_emb  = self.encoder.encode([theory], convert_to_numpy=True)[0].astype("float32")
            current_pos = momentum * current_pos + (1.0 - momentum) * theory_emb

        return chain

    # ──────────────────────────────────────────────────────────
    #  Stage 5 — Adversarial validation (steelman + single judge)
    # ──────────────────────────────────────────────────────────

    def adversarial_validate(
        self,
        theory: str,
        source: str,
        target: str,
    ) -> dict:
        """
        1. Retrieve top-3 contradictory papers from the corpus.
        2. Steelman: ask the LLM to mount the strongest defence of the theory.
        3. Judge: one strict peer reviewer weighs defence vs. contradictions.

        Returns:
            verdict  — 'PLAUSIBLE' or 'IMPLAUSIBLE'
            reasoning — the judge's one-sentence explanation
            contradicting_papers — titles of papers used
        """
        print("\n[Stage 5] Adversarial validation …")

        # Find contradictory papers
        contra_query = (
            f"limitations failures physical impossibility "
            f"connecting {source} {target}"
        )
        contra_emb   = self.encoder.encode([contra_query], convert_to_numpy=True).astype("float32")
        dists, idxs  = self.index.search(contra_emb, 3)
        contra_papers = [
            self.doc_store[self.doc_id_map[idx]]
            for dist, idx in zip(dists[0], idxs[0])
            if dist < 1.5 and self.doc_id_map[idx] in self.doc_store
        ]

        if not contra_papers:
            print("  No relevant contradictory literature found — theory passes.")
            return {
                "verdict":               "PLAUSIBLE",
                "reasoning":             "No contradictory literature found in corpus.",
                "contradicting_papers":  [],
            }

        contra_context = "\n".join(
            f"[C{i+1}] {p['title']}: {p['abstract'][:200]}…"
            for i, p in enumerate(contra_papers)
        )

        # Steelman: let the LLM defend before the judge rules
        steelman_prompt = f"""You are an advocate for this theory:
{theory}

The following contradictory papers have been raised. Write the strongest
possible scientific defence in 3 sentences. Be specific and mechanistic."""
        try:
            steelman = self.groq.chat.completions.create(
                messages=[{"role": "user", "content": steelman_prompt}],
                model="llama-3.1-8b-instant",
                temperature=0.4,
                max_tokens=150,
            ).choices[0].message.content.strip()
        except Exception:
            steelman = "(steelman unavailable)"

        # Single strict judge
        judge_prompt = f"""You are a harsh peer reviewer.

Proposed theory:
{theory}

Strongest defence of this theory:
{steelman}

Contradictory papers:
{contra_context}

Considering both the defence and the contradictions, is this theory
scientifically plausible?
Respond ONLY with PLAUSIBLE or IMPLAUSIBLE, followed by one sentence of reasoning."""

        verdict   = "PLAUSIBLE"
        reasoning = ""
        try:
            response  = self.groq.chat.completions.create(
                messages=[{"role": "user", "content": judge_prompt}],
                model="llama-3.1-8b-instant",
                temperature=0.0,
                max_tokens=80,
            ).choices[0].message.content.strip()
            verdict   = "IMPLAUSIBLE" if response.upper().startswith("IMPLAUSIBLE") else "PLAUSIBLE"
            reasoning = response
        except Exception as e:
            reasoning = f"Judge error: {e}"

        print(f"  Verdict: {verdict}")
        return {
            "verdict":              verdict,
            "reasoning":            reasoning,
            "contradicting_papers": [p["title"] for p in contra_papers],
        }

    # ──────────────────────────────────────────────────────────
    #  Final synthesis
    # ──────────────────────────────────────────────────────────

    def synthesise_framework(
        self,
        source: str,
        target: str,
        chain: list[str],
        validation: dict,
    ) -> str:
        """
        Collapse the full hop chain into one grand theoretical framework,
        incorporating the validation verdict.
        """
        print("\n[Final] Synthesising grand framework …")
        chain_text = "\n".join(f"[Hop {i+1}] {step}" for i, step in enumerate(chain))
        prompt = f"""You are a visionary theoretical scientist.

We traversed the latent space from '{source}' to '{target}' in {len(chain)} hops
through topological voids in the literature.

Intermediate theories discovered:
{chain_text}

Peer-review verdict: {validation['verdict']}
Reviewer note: {validation['reasoning']}
Contradicted by: {', '.join(validation['contradicting_papers']) or 'none'}

Synthesise the chain into ONE cohesive theoretical framework (≤500 words).
Explicitly show the progression: source domain → intermediate steps → target domain.
Acknowledge any contested aspects where relevant. Use a precise scientific tone."""

        try:
            return self.groq.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant",
                temperature=0.7,
                max_tokens=600,
            ).choices[0].message.content.strip()
        except Exception as e:
            return f"Framework synthesis failed: {e}"

    # ──────────────────────────────────────────────────────────
    #  Convenience: run full pipeline
    # ──────────────────────────────────────────────────────────

    def run(self, source: str, target: str, hops: int = 3) -> dict:
        """
        End-to-end pipeline. Returns a dict with:
            source, target, boundary_papers,
            theoretical_chain, validation, grand_framework
        """
        print(f"\n{'='*60}")
        print(f"Topological Void RAG: '{source}' → '{target}'")
        print(f"{'='*60}\n")

        # Stage 2: find the void
        src_emb   = self.encoder.encode([source], convert_to_numpy=True)[0]
        tgt_emb   = self.encoder.encode([target], convert_to_numpy=True)[0]
        print("[Stage 2] Radial fan void scan …")
        void_centroid = self._radial_fan_scan(src_emb, tgt_emb)

        # Stage 3: boundary papers for the top-level void
        print("[Stage 3] Boundary retrieval …")
        boundary = self._retrieve_boundary(void_centroid, source, target, top_k=6)

        # Stage 4: multi-hop synthesis
        chain = self.multi_hop_synthesis(source, target, hops=hops)

        # Stage 5: validate the full chain
        validation = self.adversarial_validate(
            theory="\n".join(chain),
            source=source,
            target=target,
        )

        # Final framework
        framework = self.synthesise_framework(source, target, chain, validation)

        return {
            "source":            source,
            "target":            target,
            "boundary_papers":   [p["title"] for p in boundary],
            "theoretical_chain": chain,
            "validation":        validation,
            "grand_framework":   framework,
        }


# ──────────────────────────────────────────────────────────────
#  CLI
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, os, pprint

    parser = argparse.ArgumentParser(description="Topological Void RAG")
    parser.add_argument("--source",   required=True,  help="Source domain")
    parser.add_argument("--target",   required=True,  help="Target domain")
    parser.add_argument("--hops",     type=int, default=3)
    args = parser.parse_args()

    groq_key = os.environ.get("GROQ_API_KEY", "")
    if not groq_key:
        raise ValueError("Set the GROQ_API_KEY environment variable.")

    rag = TopologicalVoidRAG(groq_api_key=groq_key)
    mandatory_corpora = [
        "arxiv-metadata-oai-snapshot.json",
        "pubmed-metadata-oai-snapshot.json",
    ]
    docs_per_corpus = 10_000
    for corpus in mandatory_corpora:
        if not os.path.exists(corpus):
            raise FileNotFoundError(
                f"Missing required dataset: {corpus}. "
                "Both arXiv and PubMed corpora are mandatory."
            )
        print(f"\nLoading mandatory corpus: {corpus} ({docs_per_corpus} docs)")
        rag.build_topology(corpus, max_docs=docs_per_corpus)

    result = rag.run(args.source, args.target, hops=args.hops)

    print(f"\n{'='*60}")
    print("GRAND THEORETICAL FRAMEWORK")
    print(f"{'='*60}")
    print(result["grand_framework"])
    print(f"\nValidation: {result['validation']['verdict']}")
    print(f"Reasoning:  {result['validation']['reasoning']}")
    print("\nFull result:")
    pprint.pprint(result, width=100)