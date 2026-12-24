"""RAGLens FastAPI backend.

Run locally:
    pip install -r requirements.txt
    uvicorn backend.main:app --reload

It imports the exact evaluation engine that powers the deployed
serverless API (api/evaluate.py), so local and production behaviour match.
"""
import os
import sys

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "api"))
from evaluate import compare, evaluate, search_only  # noqa: E402

app = FastAPI(title="RAGLens", version="1.0.0",
              description="RAG retrieval evaluation: chunking, hybrid search, Recall@k / MRR.")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


class Document(BaseModel):
    title: str = "Document"
    text: str


class EvalQuery(BaseModel):
    question: str
    expected_docs: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class Config(BaseModel):
    strategy: str = "recursive"
    chunk_size: int = 600
    overlap: int = 80
    top_k: int = 5
    alpha: float = 0.5


class EvaluateRequest(BaseModel):
    documents: list[Document]
    queries: list[EvalQuery]
    config: Config = Field(default_factory=Config)


class CompareRequest(BaseModel):
    documents: list[Document]
    queries: list[EvalQuery]
    config_a: Config = Field(default_factory=Config)
    config_b: Config = Field(default_factory=Config)


class SearchRequest(BaseModel):
    documents: list[Document]
    query: str
    config: Config = Field(default_factory=Config)


@app.get("/health")
def health():
    return {"service": "raglens", "status": "ok"}


@app.post("/evaluate")
def evaluate_endpoint(req: EvaluateRequest):
    return evaluate(req.model_dump())


@app.post("/compare")
def compare_endpoint(req: CompareRequest):
    return compare(req.model_dump())


@app.post("/search")
def search_endpoint(req: SearchRequest):
    return search_only(req.model_dump())
