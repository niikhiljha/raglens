# RAGLens — RAG Retrieval Evaluation Lab

**Live: https://raglens-lab-nine.vercel.app**

Most RAG demos never measure retrieval — they wire a vector store to an LLM and hope.
RAGLens measures the part that actually decides answer quality: **did the right chunks
get retrieved?** Drop in your documents and labelled questions, then compare chunking
strategies and hybrid retrieval with real IR metrics, before an LLM ever sees the context.

Built by **Nikhil Kumar Jha**, Software Engineer (Python · FastAPI · LangGraph · Graph RAG · MCP · AWS).

## What it does

- **Corpus in, chunks out** — paste documents or upload `.txt` / `.md` files; four chunking
  strategies (recursive paragraph→sentence, paragraph, sentence, fixed-size) with
  configurable chunk size and overlap.
- **Hybrid retrieval, implemented from scratch** — BM25 + TF-IDF cosine similarity in pure
  Python (no external services, no API keys), fused with a tunable α weight.
- **Real evaluation metrics** — Recall@k, Precision@k, Hit Rate, MRR, keyword coverage
  (a groundedness proxy: does the retrieved context contain the facts the answer needs?),
  plus per-query and p95 latency.
- **A/B config comparison** — run two pipeline configs (e.g. recursive 600-char chunks vs
  fixed 240-char chunks) on the same eval set and see metric deltas side by side.
- **Per-question breakdown** — every question shows the exact chunks retrieved, their scores
  (fused / BM25 / cosine) and keyword highlights.
- **Ad-hoc search** — type any query and see precisely which chunks your LLM would receive.
- **Exports** — download results as JSON or CSV, or copy a Markdown report for a PR description.

## Architecture

```
index.html          Single-page UI (no build step, mobile responsive)
api/evaluate.py     Evaluation engine + Vercel serverless handler (pure stdlib)
backend/main.py     FastAPI backend importing the same engine module
tests/              unittest suite for chunking, metrics, compare and search
```

The deployed serverless API and the local FastAPI backend import the **same engine
module**, so production behaviour and local behaviour cannot drift apart.

## Run locally

```bash
# Tests (no dependencies needed)
python -m unittest discover -s tests -v

# FastAPI backend
pip install -r requirements.txt
uvicorn backend.main:app --reload
# POST /evaluate  {"documents": [...], "queries": [...], "config": {...}}
# POST /compare   {"documents": [...], "queries": [...], "config_a": {...}, "config_b": {...}}
# POST /search    {"documents": [...], "query": "...", "config": {...}}
```

## Why retrieval evaluation matters

Chunk size, overlap, top-k and the sparse/dense mix change RAG quality more than most
prompt tweaks — and they are measurable offline, deterministically, in milliseconds.
RAGLens is the small lab bench for that loop: change one knob, rerun the eval set,
keep the config that wins on Recall@k and MRR instead of vibes.

## Licence

MIT
