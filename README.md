# Topological Void RAG

A research project exploring retrieval-augmented generation with topological data analysis. It includes Python pipelines for building and comparing retrieval approaches, experiment scripts, and HTML visualizations.

## Setup

1. Install Python 3.10 or newer.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Set `GROQ_API_KEY` in your environment before running components that call Groq. Keep API keys out of source files and commits.
5. Place the arXiv and PubMed metadata datasets beside the scripts that consume them. The datasets are not included in this repository because of their size.

## Project files

- `app.py` — Flask application for the topological RAG demo.
- `tda_void_rag.py`, `peris_tda_rag.py`, `trad_rag.ipynb` — retrieval pipeline implementations and notebook.
- `run_experiments.py`, `compare_three_pipelines.py` — experiment runners and comparisons.
- `tda_dashboard_builder.py` and the HTML files — visualization builders and dashboards.

## Run the web app

```powershell
python app.py
```

The app expects the dataset files referenced in `app.py` to be present locally.
