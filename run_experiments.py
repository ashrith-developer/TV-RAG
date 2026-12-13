import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import json
import os
from groq import Groq
from tqdm import tqdm
from numpy.linalg import norm
import sys

def cosine_sim(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))

class DiscoveryEvaluator:
    def __init__(self, groq_api_key: str):
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        self.vector_dim = self.encoder.get_sentence_embedding_dimension()
        self.index = faiss.IndexFlatL2(self.vector_dim)
        self.doc_store = {}
        self.doc_id_map = []
        self.groq_client = Groq(api_key=groq_api_key)
        
    def build_corpus(self, filepath: str, max_docs=5000):
        print(f"Building Evaluation Corpus from {max_docs} papers...")
        abstracts = []
        with open(filepath, 'r', encoding='utf-8') as f:
            count = 0
            for line in f:
                if count >= max_docs: break
                try:
                    paper = json.loads(line.strip())
                    doc_id = paper.get('id')
                    self.doc_store[doc_id] = {'title': paper.get('title'), 'abstract': paper.get('abstract')}
                    abstracts.append(paper.get('abstract', ''))
                    self.doc_id_map.append(doc_id)
                    count += 1
                except: continue
        embeddings = self.encoder.encode(abstracts, convert_to_numpy=True)
        self.index.add(embeddings)
        
    def standard_rag(self, source, target):
        # Baseline RAG: Retrieve top 2 papers for source, top 2 for target
        s_emb = self.encoder.encode([source], convert_to_numpy=True)
        t_emb = self.encoder.encode([target], convert_to_numpy=True)
        
        _, s_idx = self.index.search(s_emb, 2)
        _, t_idx = self.index.search(t_emb, 2)
        
        context = ""
        for i in s_idx[0]: context += f"Source context: {self.doc_store[self.doc_id_map[i]]['abstract'][:200]}\n"
        for i in t_idx[0]: context += f"Target context: {self.doc_store[self.doc_id_map[i]]['abstract'][:200]}\n"
        
        prompt = f"Combine {source} and {target} using this context:\n{context}\nGenerate a scientific theory linking them."
        try:
            return self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}], model="llama-3.1-8b-instant", max_tokens=300
            ).choices[0].message.content.strip()
        except: return ""

    def tda_rag(self, source, target):
        # TDA-RAG pipeline
        s_emb = self.encoder.encode([source], convert_to_numpy=True)[0]
        t_emb = self.encoder.encode([target], convert_to_numpy=True)[0]
        step = (t_emb - s_emb) / 10
        max_dist = -1
        best_pt = None
        for i in range(1, 10):
            pt = np.array([s_emb + step*i]).astype('float32')
            d, _ = self.index.search(pt, 1)
            if d[0][0] > max_dist:
                max_dist = d[0][0]
                best_pt = pt
        _, idx = self.index.search(best_pt, 4)
        context = ""
        for i in idx[0]: context += f"Boundary paper: {self.doc_store[self.doc_id_map[i]]['abstract'][:200]}\n"
        prompt = f"Fill the scientific void between {source} and {target} bounded strictly by these papers:\n{context}\nGenerate a highly novel theoretical framework."
        try:
            return self.groq_client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}], model="llama-3.1-8b-instant", max_tokens=300
            ).choices[0].message.content.strip()
        except: return ""

    def evaluate_theory(self, theory, source, target):
        t_emb = self.encoder.encode([theory], convert_to_numpy=True)
        s_emb = self.encoder.encode([source], convert_to_numpy=True)[0]
        tar_emb = self.encoder.encode([target], convert_to_numpy=True)[0]
        
        # Metric 1: Novelty (Distance to nearest known paper)
        d, _ = self.index.search(t_emb, 1)
        novelty = float(d[0][0])
        
        # Metric 2: Symmetry (Difference in cosine similarity between domain A and B)
        t_vec = t_emb[0]
        sim_source = cosine_sim(t_vec, s_emb)
        sim_target = cosine_sim(t_vec, tar_emb)
        symmetry_error = abs(sim_source - sim_target) # Closer to 0 is better
        
        return novelty, symmetry_error

if __name__ == "__main__":
    API_KEY = os.environ.get("GROQ_API_KEY")
    if not API_KEY:
        raise ValueError("Set the GROQ_API_KEY environment variable.")
    evaluator = DiscoveryEvaluator(groq_api_key=API_KEY)
    
    dataset = 'arxiv-metadata-oai-snapshot.json'
    try:
        evaluator.build_corpus(dataset, 5000)
    except Exception as e:
        print("Error loading corpus:", e)
        sys.exit(1)
        
    pairs = [
        ("transformer networks", "protein folding"), 
        ("quantum computing", "macroeconomics"),
        ("topology", "neural networks")
    ]
    
    results_md = "\n### TDA-RAG vs Standard RAG: Quantitative Benchmarks\n\n"
    results_md += "| Domain Pair | Model Architecture | Novelty Score (Higher=Better) | Symmetry Error (Lower=Better) |\n"
    results_md += "|:---|:---|:---|:---|\n"
    
    for src, tgt in pairs:
        print(f"\nEvaluating: {src} <-> {tgt}...")
        
        # Run Standard RAG
        std_theory = evaluator.standard_rag(src, tgt)
        std_nov, std_sym = evaluator.evaluate_theory(std_theory, src, tgt)
        
        # Run TDA RAG
        tda_theory = evaluator.tda_rag(src, tgt)
        tda_nov, tda_sym = evaluator.evaluate_theory(tda_theory, src, tgt)
        
        results_md += f"| {src} & {tgt} | Standard RAG | {std_nov:.4f} | {std_sym:.4f} |\n"
        results_md += f"| {src} & {tgt} | **TDA-RAG** | **{tda_nov:.4f}** | **{tda_sym:.4f}** |\n"

    print("\n================ EVALUATION COMPLETE ================\n")
    print(results_md)
