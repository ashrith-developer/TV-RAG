import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import json
import os
from groq import Groq
from tqdm import tqdm
import sys

class LatentInterpolationRAG:
    """
    Latent Space Interpolation RAG (LSI-RAG)
    A completely Graph-Free, Physics-Inspired architecture for Cross-Domain Innovation.
    """
    def __init__(self, groq_api_key: str, embedding_model='all-MiniLM-L6-v2'):
        self.encoder = SentenceTransformer(embedding_model)
        # We only use FAISS (Vector Space). No Graph needed.
        self.vector_dim = self.encoder.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatL2(self.vector_dim)
        
        self.doc_store = {}
        self.doc_id_map = []
        self.groq_client = Groq(api_key=groq_api_key)

    def stream_arxiv_data(self, filepath: str, max_docs: int = 10000):
        with open(filepath, 'r', encoding='utf-8') as f:
            count = 0
            for line in f:
                if max_docs is not None and count >= max_docs: break
                try:
                    yield json.loads(line.strip())
                    count += 1
                except json.JSONDecodeError:
                    continue

    def build_latent_space(self, filepath: str, max_docs: int = 10000):
        print(f"Building Continuous Latent Space from {max_docs} papers...")
        abstracts = []
        for paper in tqdm(self.stream_arxiv_data(filepath, max_docs), desc="Reading Papers"):
            doc_id = paper.get('id')
            self.doc_store[doc_id] = {'title': paper.get('title'), 'abstract': paper.get('abstract')}
            abstracts.append(paper.get('abstract', ''))
            self.doc_id_map.append(doc_id)
            
        print("Mapping universe of papers into Vector Coordinates...")
        embeddings = self.encoder.encode(abstracts, convert_to_numpy=True, show_progress_bar=True)
        self.index.add(embeddings)

    def latent_walk(self, source: str, target: str, steps: int = 3):
        """
        THE NOVELTY: Generative Latent Interpolation.
        We draw a straight mathematical line through the vector space between Domain A and Domain B.
        We then generate imaginary coordinates along that line, and query FAISS for the real papers 
        that happen to exist closest to those imaginary mathematical waypoints.
        """
        # 1. Project domains into space
        source_emb = self.encoder.encode([source], convert_to_numpy=True)[0]
        target_emb = self.encoder.encode([target], convert_to_numpy=True)[0]
        
        # 2. Calculate vector trajectory
        vector_delta = target_emb - source_emb
        step_vector = vector_delta / (steps + 1)
        
        waypoints = []
        # 3. Generate imaginary mathematical midpoints
        for i in range(1, steps + 1):
            midpoint = source_emb + (step_vector * i)
            waypoints.append(midpoint)
            
        waypoints = np.array(waypoints).astype('float32')
        
        # 4. Search for the real-world papers existing in the "Void" between the domains
        distances, indices = self.index.search(waypoints, 1)
        
        bridge_papers = []
        for i in range(steps):
            doc_id = self.doc_id_map[indices[i][0]]
            bridge_papers.append(self.doc_store[doc_id])
            
        return bridge_papers

    def synthesize_innovation(self, source: str, target: str, bridge_papers: list):
        print("\n--- Groq Latent Synthesis ---")
        context = ""
        for idx, paper in enumerate(bridge_papers):
            context += f"\nWaypoint {idx+1} Paper: {paper['title']}\nAbstract Snapshot: {paper['abstract'][:300]}...\n"
            
        prompt = f"""You are a visionary theoretical scientist. We have bypassed traditional graph networks. 
Instead, we mathematically interpolated the vector space between '{source}' and '{target}'. 
The papers we found existing at the exact mathematical midpoints between these two domains are:
{context}

These papers represent the latent semantic stepping stones hidden in the scientific void between the two fields. 
Synthesize a single, brilliant, highly novel innovation theory connecting '{source}' to '{target}' based exclusively on the progression of these midpoint papers."""

        try:
            response = self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant",
                temperature=0.5,
                max_tokens=350
            ).choices[0].message.content.strip()
            return response
        except Exception as e:
            return f"Error: {e}"

if __name__ == "__main__":
    API_KEY = os.environ.get("GROQ_API_KEY")
    if not API_KEY:
        raise ValueError("Set the GROQ_API_KEY environment variable.")
    lsi = LatentInterpolationRAG(groq_api_key=API_KEY)
    
    dataset = 'arxiv-metadata-oai-snapshot.json'
    try:
        lsi.build_latent_space(dataset, max_docs=10000)
    except FileNotFoundError:
        print(f"Error: Could not find {dataset}")
        sys.exit(1)
        
    source_domain = "transformer attention mechanisms"
    target_domain = "protein folding dynamics"
    
    print(f"\n=======================================================")
    print(f"Performing Mathematical Latent Walk from '{source_domain}' to '{target_domain}'...")
    print(f"=======================================================\n")
    
    # Take 3 mathematical steps between AI and Biology
    papers = lsi.latent_walk(source_domain, target_domain, steps=3)
    
    for idx, p in enumerate(papers):
        print(f"[Latent Waypoint {idx+1}]: {p['title']}")
        
    synthesis = lsi.synthesize_innovation(source_domain, target_domain, papers)
    print(f"\n*** GENERATED INNOVATION THEORY ***\n\n{synthesis}")
