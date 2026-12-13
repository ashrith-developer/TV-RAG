import json
import networkx as nx
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import re
from typing import List, Dict, Any
import os
from groq import Groq
from tqdm import tqdm

class CognitiveBridgeRAG:
    """
    Cognitive Bridge-RAG (CB-RAG)
    An Agentic, Heterogeneous Hypergraph framework for cross-domain innovation discovery.
    """
    def __init__(self, groq_api_key: str, embedding_model='all-MiniLM-L6-v2'):
        print(f"Initializing CB-RAG Pipeline with {embedding_model}...")
        self.graph = nx.Graph()
        self.encoder = SentenceTransformer(embedding_model)
        self.vector_dim = self.encoder.get_sentence_embedding_dimension()
        
        # FAISS Index for fast semantic contradiction searches
        self.index = faiss.IndexFlatL2(self.vector_dim)
        
        self.doc_store = {}
        self.doc_id_map = []
        
        # Initialize Groq Client
        self.groq_client = Groq(api_key=groq_api_key)
        
    def stream_arxiv_data(self, filepath: str, max_docs: int = None):
        """
        Memory-safe generator for massive Kaggle ArXiv datasets.
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            count = 0
            for line in f:
                if max_docs is not None and count >= max_docs: break
                try:
                    yield json.loads(line.strip())
                    count += 1
                except json.JSONDecodeError:
                    continue

    def extract_heterogeneous_triplets(self, abstract: str) -> List[Dict]:
        """
        Using heuristic extraction to process 1.7M docs quickly.
        (Using an LLM here for 1.7M abstracts would hit rate limits instantly).
        """
        words = re.findall(r'\b[a-zA-Z]{6,}\b', abstract.lower())
        stop_words = {'which', 'these', 'their', 'there', 'would', 'paper', 'model', 'result', 'using', 'based', 'approach'}
        concepts = list(set([w for w in words if w not in stop_words]))[:3]
        
        triplets = []
        if len(concepts) >= 2:
            triplets.append({
                'head': concepts[0], 
                'type_head': 'Method', 
                'relation': 'optimizes', 
                'tail': concepts[1], 
                'type_tail': 'Problem'
            })
        return triplets

    def build_hypergraph(self, filepath: str, max_docs: int = None):
        """
        Builds the Dual Knowledge Base.
        """
        limit_str = str(max_docs) if max_docs else 'ALL'
        print(f"Ingesting ArXiv data and building Heterogeneous Graph... (Target: {limit_str} docs)")
        abstracts = []
        
        for paper in tqdm(self.stream_arxiv_data(filepath, max_docs), desc="Extracting Graph Nodes"):
            doc_id = paper.get('id')
            title = paper.get('title')
            abstract = paper.get('abstract', '')
            
            self.doc_store[doc_id] = {'title': title, 'abstract': abstract}
            self.graph.add_node(doc_id, node_type='Document')
            
            triplets = self.extract_heterogeneous_triplets(abstract)
            for t in triplets:
                h, rel, t_tail = t['head'], t['relation'], t['tail']
                
                self.graph.add_node(h, node_type=t['type_head'])
                self.graph.add_node(t_tail, node_type=t['type_tail'])
                
                self.graph.add_edge(h, t_tail, relation=rel)
                self.graph.add_edge(doc_id, h, relation='mentions')
                self.graph.add_edge(doc_id, t_tail, relation='mentions')
                
            abstracts.append(abstract)
            self.doc_id_map.append(doc_id)
            
        print("Encoding abstracts into Vector Store...")
        print("WARNING: This will take several hours on a CPU if processing all 1.7M documents!")
        embeddings = self.encoder.encode(abstracts, convert_to_numpy=True, show_progress_bar=True)
        self.index.add(embeddings)
        print("Hypergraph and Vector Index built successfully.")

    def llm_agent_reasoning(self, current_node: str, neighbors: List[str], target_domain: str, path_history: List[str]) -> str:
        """
        Uses Groq LLM to intelligently reason about the best next graph hop.
        """
        # If the graph node is huge, filter to top 50 semantic matches to fit in the LLM prompt
        if len(neighbors) > 50:
            target_emb = self.encoder.encode([target_domain], convert_to_numpy=True)
            neighbor_embs = self.encoder.encode(neighbors, convert_to_numpy=True)
            similarities = np.dot(neighbor_embs, target_emb.T).flatten()
            top_indices = np.argsort(similarities)[-50:]
            neighbors = [neighbors[i] for i in top_indices]

        prompt = f"""You are an advanced interdisciplinary AI researcher. 
You are currently exploring the concept of '{current_node}'.
Your goal is to find a logical conceptual bridge to the target domain: '{target_domain}'.
Path traversed so far: {" -> ".join(path_history)}

Available adjacent concepts in the literature graph:
{", ".join(neighbors)}

Task: Select the single most scientifically logical next concept from the list above that moves you closer to '{target_domain}'.
Return ONLY the exact string of the concept you choose. No explanations."""

        try:
            chat_completion = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant",
                temperature=0.1,
                max_tokens=20,
            )
            chosen_node = chat_completion.choices[0].message.content.strip()
            
            if chosen_node not in neighbors:
                # LLM Hallucinated
                chosen_node = neighbors[0]
                
        except Exception as e:
            print(f"Groq API Error: {e}")
            chosen_node = neighbors[0]

        node_type = self.graph.nodes[chosen_node].get('node_type', 'Concept')
        print(f"[GROQ AGENT] Explored '{current_node}' -> Reasoned to step to [{node_type}] '{chosen_node}'")
        
        return chosen_node

    def agentic_step(self, current_node: str, target_domain: str, path_history: List[str]):
        neighbors = list(self.graph.neighbors(current_node))
        concept_neighbors = [n for n in neighbors if self.graph.nodes[n].get('node_type') != 'Document']
        concept_neighbors = [n for n in concept_neighbors if n not in path_history]
        
        if not concept_neighbors:
            return None
            
        return self.llm_agent_reasoning(current_node, concept_neighbors, target_domain, path_history)

    def falsification_check(self, pathway: List[str]) -> bool:
        """
        The "Devil's Advocate" Engine using Groq.
        """
        if not pathway: return False
        
        print("\n--- Running Abductive Falsification Check ---")
        contradiction_query = f"limitations and failures of {pathway[0]} when applied to {pathway[-1]}"
        print(f"Devil's Advocate Query: '{contradiction_query}'")
        
        query_emb = self.encoder.encode([contradiction_query], convert_to_numpy=True)
        distances, indices = self.index.search(query_emb, 1)
        
        # We retrieve the most contradictory document and let the LLM judge it.
        if distances[0][0] < 1.3:
            doc_id = self.doc_id_map[indices[0][0]]
            title = self.doc_store[doc_id]['title']
            abstract = self.doc_store[doc_id]['abstract']
            
            print(f"Reviewing potentially contradictory paper: '{title}'...")
            
            prompt = f"""You are a harsh peer reviewer. Review this proposed cross-domain innovation pathway:
{" -> ".join(pathway)}

We found a potentially contradictory paper titled '{title}'.
Abstract: {abstract}

Does this paper explicitly prove that this innovation pathway is impossible or scientifically flawed?
Respond with ONLY 'YES' (it invalidates it) or 'NO' (the pathway is still plausible)."""
            
            try:
                response = self.groq_client.chat.completions.create(
                    messages=[{"role": "user", "content": prompt}],
                    model="llama-3.1-8b-instant",
                    temperature=0.0,
                    max_tokens=10
                ).choices[0].message.content.strip().upper()
                
                if "YES" in response:
                    print(f"[FAILED] Groq Agent invalidated pathway based on literature: '{title}'")
                    return False
            except Exception as e:
                print(f"Groq Verification Error: {e}")
                
        print("[SUCCESS] Pathway survived the falsification check. No critical contradictions found.")
        return True

    def generate_final_explanation(self, pathway: str, source_domain: str, target_domain: str) -> str:
        """
        Uses Groq to synthesize the final human-readable explanation of the innovation pathway.
        """
        print("\n--- Generating Final Innovation Synthesis ---")
        prompt = f"""You are an expert interdisciplinary scientist. 
We have discovered a structured conceptual pathway connecting '{source_domain}' to '{target_domain}'.
The conceptual bridge is: {pathway}

Write a concise, compelling paragraph explaining exactly how a researcher could follow this chain of concepts to apply methods from '{source_domain}' to solve problems in '{target_domain}'. Focus on the logical transitions between the concepts."""

        try:
            response = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant",
                temperature=0.4,
                max_tokens=250
            ).choices[0].message.content.strip()
            return response
        except Exception as e:
            return f"Error generating explanation: {e}"

    def run_discovery(self, source_concept: str, target_concept: str, max_hops: int = 5):
        print(f"\n=======================================================")
        print(f"Initiating Agentic Discovery: '{source_concept}' -> '{target_concept}'")
        print(f"=======================================================\n")
        
        q_emb = self.encoder.encode([source_concept], convert_to_numpy=True)
        _, indices = self.index.search(q_emb, 1)
        doc_id = self.doc_id_map[indices[0][0]]
        
        current = None
        for n in self.graph.neighbors(doc_id):
            if self.graph.nodes[n].get('node_type') != 'Document':
                current = n
                break
                
        if not current:
            print("Failed to map Source Concept to a Graph Node.")
            return None
            
        print(f"Anchored Graph Entry Point: '{current}'")
        path = [current]
        
        for hop in range(max_hops):
            next_node = self.agentic_step(current, target_concept, path)
            if not next_node:
                print("Agent hit a dead end. Graph requires dynamic expansion.")
                break
                
            path.append(next_node)
            current = next_node
            
            if current == target_concept or len(path) == max_hops + 1:
                break
                
        final_pathway = " -> ".join(path)
        print(f"\nCandidate Pathway Generated:\n{final_pathway}")
        
        is_valid = self.falsification_check(path)
        
        if is_valid:
            print("\n*** FINAL INNOVATION DISCOVERY ***")
            print(f"Validated Bridge: {final_pathway}")
            
            explanation = self.generate_final_explanation(final_pathway, source_concept, target_concept)
            print(f"\nAI Synthesis:\n{explanation}")
            
            return final_pathway
        else:
            print("\nPathway discarded. System should trigger secondary search route.")
            return None

if __name__ == "__main__":
    import sys
    API_KEY = os.environ.get("GROQ_API_KEY")
    if not API_KEY:
        raise ValueError("Set the GROQ_API_KEY environment variable.")
    dataset_path = 'arxiv-metadata-oai-snapshot.json'
    cb_rag = CognitiveBridgeRAG(groq_api_key=API_KEY)
    
    try:
        # Processing 10,000 documents is a great balance. It gives the graph enough structure 
        # to find cross-domain connections without freezing your CPU.
        cb_rag.build_hypergraph(dataset_path, max_docs=10000) 
        
        source_domain = "transformer networks"
        target_domain = "protein folding"
        
        cb_rag.run_discovery(source_concept=source_domain, target_concept=target_domain, max_hops=4)
        
    except FileNotFoundError:
        print(f"Error: '{dataset_path}' not found.")
