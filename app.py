import os
import sys
import random
import json
import numpy as np
import networkx as nx
from flask import Flask, request, jsonify, render_template
from sklearn.decomposition import PCA

# Add current dir to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from tda_void_rag import TopologicalVoidRAG

app = Flask(__name__)

# Initialize RAG pipeline and load topology
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
tda_rag = TopologicalVoidRAG(groq_api_key=GROQ_API_KEY)

# Load topology once at startup
DATASETS = [
    'arxiv-metadata-oai-snapshot.json',
    'pubmed-metadata-oai-snapshot.json'
]
DOCS_PER_DATASET = 10000

print("=== STARTING WEB SERVER ===")
print(f"Loading datasets and building topological vector space (limit: {DOCS_PER_DATASET} docs per dataset)...")
for dataset in DATASETS:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), dataset)
    if os.path.exists(path):
        tda_rag.build_topology(path, max_docs=DOCS_PER_DATASET)
    else:
        print(f"Warning: Dataset not found: {path}")

print("=== MANIFOLD TOPOLOGY BUILD COMPLETE ===")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/traverse', methods=['POST'])
def api_traverse():
    data = request.json or {}
    source = data.get('source', '').strip()
    target = data.get('target', '').strip()
    hops = int(data.get('hops', 3))

    if not source or not target:
        return jsonify({'error': 'Source and Target domains are required.'}), 400

    print(f"\n--- API Request: '{source}' -> '{target}' ({hops} hops) ---")
    try:
        # 1. Run Traversal
        theoretical_chain = tda_rag.multi_hop_void_discovery(source, target, hops=hops)
        
        # 2. Synthesize Grand Unified Framework
        grand_framework = tda_rag.synthesize_chain_into_framework(source, target, theoretical_chain)
        
        # 3. Falsification Check
        is_valid = tda_rag.falsification_check(grand_framework, source, target)
        
        if is_valid:
            validation_text = "This framework has been verified as mathematically filling a topological void while remaining unfalsified by current scientific literature."
        else:
            validation_text = "Theory failed abductive falsification. known contradictory scientific literature was detected."

        # 4. Build NetworkX Graph JSON
        # Sample background papers
        num_background = min(200, len(tda_rag.doc_id_map))
        bg_papers_data = []
        if num_background > 0:
            bg_indices = random.sample(range(len(tda_rag.doc_id_map)), num_background)
            for idx in bg_indices:
                doc_id = tda_rag.doc_id_map[idx]
                doc_info = tda_rag.doc_store[doc_id]
                try:
                    paper_emb = tda_rag.index.reconstruct(int(idx)).tolist()
                    bg_papers_data.append({
                        'title': doc_info['title'],
                        'abstract': doc_info['abstract'],
                        'emb': paper_emb
                    })
                except Exception:
                    continue

        # Collect Nodes and Embeddings
        all_nodes = []
        
        # Source
        source_emb = tda_rag.traversal_history['source']['emb']
        all_nodes.append({
            'type': 'source',
            'id': 'source',
            'label': tda_rag.traversal_history['source']['text'],
            'emb': source_emb,
            'details': 'Initial query domain.'
        })
        
        # Target
        target_emb = tda_rag.traversal_history['target']['emb']
        all_nodes.append({
            'type': 'target',
            'id': 'target',
            'label': tda_rag.traversal_history['target']['text'],
            'emb': target_emb,
            'details': 'Target query domain.'
        })
        
        # Hops and Boundaries
        for hop in tda_rag.traversal_history['hops']:
            h_idx = hop['hop_index']
            hop_id = f"hop_{h_idx}"
            all_nodes.append({
                'type': 'hop',
                'id': hop_id,
                'label': f"Hop {h_idx} Centroid",
                'emb': hop['void_centroid'],
                'details': f"Discovered literature void center.",
                'theory': hop['theory']
            })
            for b_idx, paper in enumerate(hop['boundary_papers']):
                paper_id = f"paper_{h_idx}_{b_idx}"
                all_nodes.append({
                    'type': 'boundary',
                    'id': paper_id,
                    'label': paper['title'],
                    'emb': paper['emb'],
                    'details': paper['abstract'],
                    'hop_index': h_idx
                })

        # Background
        for bg_idx, paper in enumerate(bg_papers_data):
            paper_id = f"bg_{bg_idx}"
            all_nodes.append({
                'type': 'background',
                'id': paper_id,
                'label': paper['title'],
                'emb': paper['emb'],
                'details': paper['abstract']
            })

        # PCA Projection
        embeddings = np.array([node['emb'] for node in all_nodes])
        pca = PCA(n_components=3)
        projected = pca.fit_transform(embeddings)

        for i, node in enumerate(all_nodes):
            node['x'] = float(projected[i, 0])
            node['y'] = float(projected[i, 1])
            node['z'] = float(projected[i, 2])
            del node['emb']

        # Build Graph
        G = nx.Graph()
        for node in all_nodes:
            G.add_node(node['id'], **{k: v for k, v in node.items() if k != 'id'})

        # Trajectory Edges
        prev_node_id = 'source'
        num_hops = len(tda_rag.traversal_history['hops'])
        for h_idx in range(1, num_hops + 1):
            hop_id = f"hop_{h_idx}"
            if G.has_node(hop_id):
                G.add_edge(prev_node_id, hop_id, link_type='trajectory')
                prev_node_id = hop_id
        G.add_edge(prev_node_id, 'target', link_type='trajectory')

        # Boundary Edges
        for hop in tda_rag.traversal_history['hops']:
            h_idx = hop['hop_index']
            hop_id = f"hop_{h_idx}"
            for b_idx in range(len(hop['boundary_papers'])):
                paper_id = f"paper_{h_idx}_{b_idx}"
                if G.has_node(paper_id):
                    G.add_edge(hop_id, paper_id, link_type='boundary')

        # Semantic Similarity Edges
        paper_nodes = [node for node in all_nodes if node['type'] in ('boundary', 'background')]
        if len(paper_nodes) > 1:
            paper_embs = np.array([embeddings[all_nodes.index(node)] for node in paper_nodes])
            norms = np.linalg.norm(paper_embs, axis=1, keepdims=True)
            normalized_embs = paper_embs / (norms + 1e-9)
            sim_matrix = np.dot(normalized_embs, normalized_embs.T)
            
            for i in range(len(paper_nodes)):
                sorted_indices = np.argsort(sim_matrix[i])[::-1]
                connections = 0
                for j in sorted_indices:
                    if i == j:
                        continue
                    if sim_matrix[i, j] > 0.55:
                        G.add_edge(paper_nodes[i]['id'], paper_nodes[j]['id'], link_type='semantic', weight=float(sim_matrix[i, j]))
                        connections += 1
                        if connections >= 2:
                            break

        # Nodes and Links
        nodes_list = []
        for n_id, data in G.nodes(data=True):
            node_dict = {'id': n_id}
            node_dict.update(data)
            nodes_list.append(node_dict)
            
        links_list = []
        for u, v, data in G.edges(data=True):
            link_dict = {'source': u, 'target': v}
            link_dict.update(data)
            links_list.append(link_dict)

        traversal_history = {
            'source': tda_rag.traversal_history['source'],
            'target': tda_rag.traversal_history['target'],
            'hops': [{
                'hop_index': h['hop_index'],
                'theory': h['theory']
            } for h in tda_rag.traversal_history['hops']]
        }

        return jsonify({
            'graph': {'nodes': nodes_list, 'links': links_list},
            'traversal_history': traversal_history,
            'grand_framework': grand_framework,
            'validation_status': {'is_valid': is_valid, 'text': validation_text}
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f"Failed to run traversal: {e}"}), 500

if __name__ == '__main__':
    # Disable reloader to prevent double-loading model in memory
    app.run(host='0.0.0.0', port=5000, debug=False)
