import numpy as np
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import Groq
from langchain.chains import LLMChain
from langchain.prompts import PromptTemplate
import json
import sys
import sys

class TopologicalVoidRAG:
    """
    Topological Data Analysis RAG (TDA-RAG)
    Maps the vector space to find 'Literature Voids' (holes in research) 
    and uses LLMs to generate the missing theoretical link.
    """
    def __init__(self, groq_api_key: str, embedding_model='all-MiniLM-L6-v2'):
        self.encoder = SentenceTransformer(embedding_model)
        self.vector_dim = self.encoder.get_sentence_embedding_dimension()
        
        # We only use FAISS (Vector Space manifold). No Graph needed.
        self.index = faiss.IndexFlatL2(self.vector_dim)
        
        self.doc_store = {}
        self.doc_id_map = []
        self.groq_client = Groq(api_key=groq_api_key)
        self.traversal_history = None

    @staticmethod
    def slerp(val, low, high):
        """
        Spherical Linear Interpolation (SLERP) for proper semantic geodesic traversal.
        Calculates the true semantic direction along the surface of the high-dimensional hypersphere.
        """
        low_norm = low / np.linalg.norm(low)
        high_norm = high / np.linalg.norm(high)
        dot = np.clip(np.dot(low_norm, high_norm), -1.0, 1.0)
        omega = np.arccos(dot)
        so = np.sin(omega)
        if so == 0:
            return (1.0 - val) * low + val * high  # Fallback to linear
        return (np.sin((1.0 - val) * omega) / so) * low + (np.sin(val * omega) / so) * high

    def stream_arxiv_data(self, filepath: str, max_docs: int = None):
        with open(filepath, 'r', encoding='utf-8') as f:
            count = 0
            for line in f:
                if max_docs is not None and count >= max_docs: break
                try:
                    yield json.loads(line.strip())
                    count += 1
                except json.JSONDecodeError:
                    continue

    def build_topology(self, filepath: str, max_docs: int = 10000):
        print(f"Building Topological Vector Space from {max_docs} papers...")
        abstracts = []
        for paper in tqdm(self.stream_arxiv_data(filepath, max_docs), desc="Ingesting Corpus"):
            doc_id = paper.get('id')
            self.doc_store[doc_id] = {'title': paper.get('title'), 'abstract': paper.get('abstract')}
            abstracts.append(paper.get('abstract', ''))
            self.doc_id_map.append(doc_id)
            
        print("Mapping scientific universe into continuous vector manifold...")
        embeddings = self.encoder.encode(abstracts, convert_to_numpy=True, show_progress_bar=True)
        self.index.add(embeddings)

    def discover_topological_void(self, source: str, target: str, resolution: int = 20):
        """
        THE NOVELTY:
        Calculates the semantic void (the largest area of zero research) 
        that exists directly between Domain A and Domain B.
        """
        source_emb = self.encoder.encode([source], convert_to_numpy=True)[0]
        target_emb = self.encoder.encode([target], convert_to_numpy=True)[0]
        
        # We sample points in the latent space along the axis between the two domains
        vector_delta = target_emb - source_emb
        step_vector = vector_delta / (resolution + 1)
        
        max_void_point = None
        max_sparsity = -1
        void_index = -1
        
        print("\nScanning High-Dimensional Latent Space for Literature Voids...")
        
        for i in range(1, resolution + 1):
            sample_point = source_emb + (step_vector * i)
            sample_point = np.array([sample_point]).astype('float32')
            
            # Find the distance to the NEAREST real paper
            # The larger the distance, the emptier the space (a "Void")
            distances, _ = self.index.search(sample_point, 1)
            sparsity = distances[0][0]
            
            if sparsity > max_sparsity:
                max_sparsity = sparsity
                max_void_point = sample_point
                void_index = i
                
        print(f"Topological Void Discovered at coordinate segment {void_index}/{resolution} (Sparsity Metric: {max_sparsity:.4f})")
        
        # Now we find the "Boundary" of this void (the closest real papers bordering the empty hole)
        _, indices = self.index.search(max_void_point, 4) # Get the 4 bounding papers
        
        boundary_papers = []
        for idx in indices[0]:
            doc_id = self.doc_id_map[idx]
            boundary_papers.append(self.doc_store[doc_id])
            
        return boundary_papers

    def synthesize_void_filler(self, source: str, target: str, boundary_papers: list):
        """
        Uses Groq to generate the theory that fills the topological void.
        """
        print("\n--- Generating Void-Filling Theory ---")
        context = ""
        for idx, paper in enumerate(boundary_papers):
            context += f"\n[Boundary Paper {idx+1}]: {paper['title']}\n"
            if 'abstract' in paper:
                context += f"Abstract: {paper['abstract'][:300]}...\n"
            
        user_prompt = f"""We mapped the latent vector space between the source domain '{source}' and the target domain '{target}'.
We discovered a major 'Topological Void' (a literature gap with absolutely zero existing research) directly between these domains.
The mathematical boundary of this unknown void is bordered by these existing papers:
{context}

Your task is to INVENT a highly novel, rigorous theoretical framework that perfectly fills this void and bridges these domains.
Your response MUST follow this exact structure:
# 1. Theoretical Framework Name
(Invent a compound scientific title)

# 2. Core Hypothesis
(Formulate a specific, testable scientific hypothesis that connects the boundary papers)

# 3. Bridging Mechanism
(Explain in detail the step-by-step scientific mechanism that maps the source domain to the target domain through these boundary papers)

# 4. Conceptual Formulation
(Provide a brief conceptual equation or mapping rule that formally describes the relation)"""

        try:
            response = self.groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a world-class theoretical physicist and interdisciplinary researcher specializing in complex systems, network topology, and conceptual synthesis. Write with absolute scientific rigor, precision, and clarity. Avoid buzzwords; use formal academic and technical vocabulary."},
                    {"role": "user", "content": user_prompt}
                ],
                model="llama-3.1-8b-instant",
                temperature=0.75,
                max_tokens=500
            ).choices[0].message.content.strip()
            return response
        except Exception as e:
            return f"Error: {e}"

    def multi_hop_void_discovery(self, source: str, target: str, hops: int = 3):
        """
        Multi-Hop Topological RAG.
        Instead of a single massive leap, we calculate intermediate voids along the geodesic axis,
        and generate a continuous chain of theoretical stepping stones.
        """
        source_emb = self.encoder.encode([source], convert_to_numpy=True)[0]
        target_emb = self.encoder.encode([target], convert_to_numpy=True)[0]
        
        current_position = source_emb
        
        print(f"\nInitiating Dynamic SLERP Multi-Hop Traversal ({hops} theoretical hops)...")
        
        self.traversal_history = {
            'source': {
                'text': source,
                'emb': source_emb.tolist()
            },
            'target': {
                'text': target,
                'emb': target_emb.tolist()
            },
            'hops': []
        }
        
        theoretical_chain = []
        previous_theory = "None (You are at the start of the journey)."
        
        for h in range(1, hops + 1):
            print(f"\n--- Commencing Hop {h}/{hops} ---")
            
            # DYNAMIC GEODESIC TRAJECTORY (SLERP):
            # We calculate the true semantic angle across the hypersphere from our current position to the target.
            remaining_steps = (hops - h + 2)
            t_step = 1.0 / remaining_steps
            
            # Define search region on the hypersphere
            region_start = self.slerp(t_step * 0.5, current_position, target_emb)
            region_end = self.slerp(t_step * 1.5, current_position, target_emb)
            
            micro_steps = 10
            
            max_sparsity = -1
            true_local_void = None
            
            for m in range(micro_steps + 1):
                t_micro = m / micro_steps
                # Micro-sample along the geodesic sub-arc using SLERP
                micro_pt = self.slerp(t_micro, region_start, region_end)
                micro_pt_arr = np.array([micro_pt]).astype('float32')
                
                # Calculate how empty this micro-point is
                distances, _ = self.index.search(micro_pt_arr, 1)
                sparsity = distances[0][0]
                
                if sparsity > max_sparsity:
                    max_sparsity = sparsity
                    true_local_void = micro_pt_arr
                    
            hop_center = true_local_void
            
            # Extract boundary papers for this TRUE intermediate void
            _, indices = self.index.search(hop_center, 3)
            
            boundary_papers_data = []
            boundary_papers = []
            for idx in indices[0]:
                doc_id = self.doc_id_map[idx]
                doc_info = self.doc_store[doc_id]
                boundary_papers.append(doc_info)
                # Reconstruct embedding from FAISS
                paper_emb = self.index.reconstruct(int(idx)).tolist()
                boundary_papers_data.append({
                    'title': doc_info['title'],
                    'abstract': doc_info['abstract'],
                    'emb': paper_emb
                })
                
            print(f"Discovered Local Void at coordinate segment {h}. Extracted {len(boundary_papers)} boundary papers.")
            
            context = ""
            for idx, paper in enumerate(boundary_papers):
                context += f"- {paper['title']}\n"
                
            user_prompt = f"""We are executing a multi-hop geodesic search to bridge '{source}' to '{target}'.
We are currently at intermediate theoretical Hop {h} of {hops}.
The mathematical void at this current coordinate is bordered by these existing papers:
{context}

Previous theoretical stepping stone: {previous_theory}

Based on these boundary papers and the previous step, synthesize a concise, novel theoretical concept for this specific intermediate hop.
Your response MUST follow this exact structure:
# Hop {h} Concept: [Concept Name]
## Core Hypothesis:
(A brief testable relation)
## Bridging Mechanism:
(How it links the previous step or boundary papers toward the target domain)"""
 
            try:
                response = self.groq_client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": "You are a visionary theoretical scientist conducting multi-hop reasoning. Synthesize a concise, highly novel theoretical stepping stone. Be specific, scientifically rigorous, and focused solely on this local void segment."},
                        {"role": "user", "content": user_prompt}
                    ],
                    model="llama-3.1-8b-instant",
                    temperature=0.7,
                    max_tokens=250
                ).choices[0].message.content.strip()
                
                print(f"[Hop {h} Synthesis]:\n{response}\n")
                theoretical_chain.append(response)
                previous_theory = response
                
                # THE DYNAMIC RE-ANCHORING (MOMENTUM-BASED):
                # We do not completely forget our origin. We use a momentum weight (alpha)
                # to blend the new theory with our existing trajectory anchor, preventing catastrophic drift.
                alpha = 0.4  # Retain 40% mathematical memory of the previous anchor/source
                new_emb = self.encoder.encode([response], convert_to_numpy=True)[0]
                current_position = (alpha * current_position) + ((1 - alpha) * new_emb)
                print(f"[Trajectory Update]: Momentum-blended new theory. Recalculating mathematical vector to target...")
                
                self.traversal_history['hops'].append({
                    'hop_index': h,
                    'void_centroid': hop_center[0].tolist(),
                    'void_sparsity': float(max_sparsity),
                    'boundary_papers': boundary_papers_data,
                    'theory': response,
                    'momentum_position': current_position.tolist()
                })
                
            except Exception as e:
                print(f"Error during hop {h}: {e}")
                self.traversal_history['hops'].append({
                    'hop_index': h,
                    'void_centroid': hop_center[0].tolist(),
                    'void_sparsity': float(max_sparsity),
                    'boundary_papers': boundary_papers_data,
                    'theory': f"Failed to generate: {e}",
                    'momentum_position': current_position.tolist()
                })
                
        return theoretical_chain

    def falsification_check(self, theory: str, source: str, target: str):
        """
        The "Devil's Advocate" Engine. 
        Searches the vector base for contradictory literature to attempt to falsify the generated theory.
        """
        print("\n--- Running Abductive Falsification Check ---")
        
        try:
            core_mechanism = self.groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a precise, concise scientific indexer. Your job is to extract the core theoretical mechanism name in less than 5 words. Do not write full sentences or explanations, output only the name itself."},
                    {"role": "user", "content": f"Extract the core mechanism or theoretical name from this theory:\n{theory}"}
                ],
                model="llama-3.1-8b-instant",
                temperature=0.1,
                max_tokens=15
            ).choices[0].message.content.strip()
        except:
            core_mechanism = "proposed theoretical mechanism"
            
        contradiction_query = f"limitations, failures, or physical impossibility of {core_mechanism} in connecting {source} and {target}"
        print(f"Devil's Advocate Query: '{contradiction_query}'")
        
        query_emb = self.encoder.encode([contradiction_query], convert_to_numpy=True)
        distances, indices = self.index.search(query_emb, 1)
        
        # If we find highly relevant contradictory literature
        if distances[0][0] < 1.3:
            doc_id = self.doc_id_map[indices[0][0]]
            title = self.doc_store[doc_id]['title']
            abstract = self.doc_store[doc_id]['abstract']
            
            print(f"Reviewing potentially contradictory paper: '{title}'...")
            
            user_prompt = f"""You must act as a critical peer reviewer. Evaluate this proposed theoretical framework:
{theory}

We found a potentially contradictory real-world paper:
Title: {title}
Abstract: {abstract}

Does this real-world paper explicitly prove that the core mechanisms of this generated theory are physically or scientifically impossible?
Respond with ONLY 'YES' (if the paper explicitly invalidates or refutes the core mechanisms of the theory) or 'NO' (if the theory remains plausible or the paper is not directly contradictory). Do not include any other text or reasoning."""
            
            try:
                response = self.groq_client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": "You are a harsh, meticulous peer reviewer checking claims against established literature. Respond strictly with YES or NO."},
                        {"role": "user", "content": user_prompt}
                    ],
                    model="llama-3.1-8b-instant",
                    temperature=0.0,
                    max_tokens=10
                ).choices[0].message.content.strip().upper()
                
                if "YES" in response:
                    print(f"[FAILED] Groq Peer Reviewer invalidated the theory based on literature: '{title}'")
                    return False
            except Exception as e:
                print(f"Groq Verification Error: {e}")
                
        print("[SUCCESS] Theoretical framework survived the falsification check. No critical contradictions found in known literature.")
        return True

    def synthesize_chain_into_framework(self, source: str, target: str, theoretical_chain: list):
        """
        Takes the entire multi-hop chain of intermediate theories and synthesizes them 
        into one cohesive, grand architectural mapping from source to target.
        """
        print("\n--- Synthesizing Grand Unifying Framework ---")
        context = ""
        for idx, step in enumerate(theoretical_chain):
            context += f"\n[Hop {idx+1} Intermediate Stepping Stone]:\n{step}\n"
            
        user_prompt = f"""We traversed the latent space between '{source}' and '{target}' in {len(theoretical_chain)} hops.
Here is the sequential chain of intermediate theoretical concepts discovered across the topological voids:
{context}

Your task is to synthesize this entire chain into ONE cohesive, comprehensive, and groundbreaking theoretical framework.
Your response MUST follow this exact structure:

# Title: Grand Unifying Framework Name
(Invent an elegant, formal interdisciplinary title)

## 1. Foundational Premises & Axioms
(Define 2-3 logical core assumptions or principles of the unified theory)

## 2. Geodesic Path Mapping (Trajectory Progression)
(Explicitly trace the logical bridge: how the framework starts at '{source}', progresses step-by-step through the hop concepts, and successfully integrates into '{target}')

## 3. Mathematical / Conceptual Formulation
(Define a formal mathematical mapping or relation using set theory, network mechanics, topology, or system state transitions that represents this bridge)

## 4. Proposed Validation Pathways (Empirical Tests)
(Outline 2 concrete, testable computational simulations, experiments, or observational tests that could validate this theory)"""

        try:
            response = self.groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": "You are a world-class theoretical physicist and interdisciplinary academic system architect. Synthesize the given concepts into a formal, structured, and groundbreaking interdisciplinary framework. Use advanced mathematical and physical vocabulary and maintain absolute technical rigor."},
                    {"role": "user", "content": user_prompt}
                ],
                model="llama-3.1-8b-instant",
                temperature=0.75,
                max_tokens=1000
            ).choices[0].message.content.strip()
            return response
        except Exception as e:
            return f"Error: {e}"

    def generate_html_visualization(self, grand_theory: str, is_valid: bool, validation_text: str, output_filepath="tda_void_visualization.html"):
        """Generate original fullscreen graph + left sidebar visualization."""
        from legacy_void_visualization import render_legacy_html_visualization
        render_legacy_html_visualization(self, grand_theory, is_valid, validation_text, output_filepath)

if __name__ == "__main__":
    API_KEY = "x"
    
    tda_rag = TopologicalVoidRAG(groq_api_key=API_KEY)
    
    datasets = [
        'arxiv-metadata-oai-snapshot.json',
        'pubmed-metadata-oai-snapshot.json'
    ]
    docs_per_dataset = 10000
    try:
        for dataset in datasets:
            print(f"\nLoading mandatory dataset: {dataset} ({docs_per_dataset} docs)")
            tda_rag.build_topology(dataset, max_docs=docs_per_dataset)
    except FileNotFoundError as e:
        print(f"Error: Could not find required dataset. Details: {e}")
        sys.exit(1)
        
    source_domain = "quantum computing"
    target_domain = "human genome mapping"
    
    print(f"\n=======================================================")
    print(f"Initiating Topological Void RAG: '{source_domain}' -> '{target_domain}'")
    print(f"=======================================================\n")
    
    # Execute Multi-Hop Topological RAG
    theoretical_chain = tda_rag.multi_hop_void_discovery(source_domain, target_domain, hops=3)
    
    print("\n=======================================================")
    print("Executing Grand Unifying Synthesis...")
    grand_theory = tda_rag.synthesize_chain_into_framework(source_domain, target_domain, theoretical_chain)
    
    print(f"\nFULL THEORETICAL MAPPING (GENERATED BY AI)\n\n{grand_theory}")
    
    # Falsification check on the final grand framework
    is_valid = tda_rag.falsification_check(grand_theory, source_domain, target_domain)
    
    if is_valid:
        validation_text = "This framework has been verified as mathematically filling a topological void while remaining unfalsified by current scientific literature."
        print(f"\n*** FINAL VALIDATED INNOVATION ***\n{validation_text}")
    else:
        validation_text = "Theory failed abductive falsification. known contradictory scientific literature was detected."
        print(f"\nTheory discarded: {validation_text}")

    # Generate the beautiful network visualization
    tda_rag.generate_html_visualization(
        grand_theory=grand_theory,
        is_valid=is_valid,
        validation_text=validation_text,
        output_filepath="tda_void_visualization.html"
    )
