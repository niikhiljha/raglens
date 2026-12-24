"""RAGLens evaluation engine + Vercel serverless handler.

Pure-stdlib retrieval evaluation for RAG pipelines:
  * chunking strategies (fixed / sentence / paragraph / recursive)
  * BM25 + TF-IDF cosine hybrid retrieval (no external services)
  * Recall@k, Precision@k, Hit Rate, MRR, keyword coverage, latency
  * A/B comparison of two pipeline configs on the same eval set

The same module is imported by the FastAPI backend in ../backend/main.py,
so the deployed serverless API and the local backend never drift apart.
"""
import json
import math
import re
import time
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler

STOPWORDS = set(
    "a an the and or but if then else of at by for with about into through "
    "after over between out against during without before under around among "
    "is are was were be been being have has had do does did will would shall "
    "should can could may might must i you he she it we they me him her us "
    "them my your his its our their this that these those what which who "
    "whom when where why how as to from in on not no yes so than too very".split()
)

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*", re.IGNORECASE)
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(])")

MAX_DOCS = 60
MAX_DOC_CHARS = 60_000
MAX_QUERIES = 50
MAX_CHUNKS = 4000


def tokenize(text):
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


def content_tokens(text):
    return [t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


# ---------------------------------------------------------------- chunking
def _pack(units, chunk_size, overlap):
    """Greedily pack text units into chunks of ~chunk_size chars."""
    chunks, buf = [], ""
    for unit in units:
        unit = unit.strip()
        if not unit:
            continue
        if len(unit) > chunk_size:  # oversized unit: hard-split with overlap
            if buf:
                chunks.append(buf)
                buf = ""
            step = max(1, chunk_size - overlap)
            for i in range(0, len(unit), step):
                chunks.append(unit[i:i + chunk_size])
            continue
        candidate = (buf + " " + unit).strip() if buf else unit
        if len(candidate) <= chunk_size:
            buf = candidate
        else:
            chunks.append(buf)
            tail = buf[-overlap:] if overlap else ""
            buf = (tail + " " + unit).strip() if tail else unit
    if buf:
        chunks.append(buf)
    return [c for c in chunks if c.strip()]


def chunk_document(text, strategy="recursive", chunk_size=600, overlap=80):
    text = (text or "").strip()
    if not text:
        return []
    chunk_size = max(80, min(int(chunk_size), 8000))
    overlap = max(0, min(int(overlap), chunk_size // 2))
    if strategy == "fixed":
        step = max(1, chunk_size - overlap)
        return [text[i:i + chunk_size] for i in range(0, len(text), step)]
    if strategy == "paragraph":
        return _pack(re.split(r"\n\s*\n", text), chunk_size, overlap)
    if strategy == "sentence":
        flat = re.sub(r"\s+", " ", text)
        return _pack(SENTENCE_RE.split(flat), chunk_size, overlap)
    # recursive: paragraphs -> sentences -> fixed, like LangChain's splitter
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        if len(para) <= chunk_size:
            units.append(para)
        else:
            units.extend(SENTENCE_RE.split(para))
    return _pack(units, chunk_size, overlap)


# ---------------------------------------------------------------- retrieval
class HybridIndex:
    """BM25 + TF-IDF cosine over chunks, fused with normalised scores."""

    def __init__(self, chunks):
        self.chunks = chunks  # list of dicts: id, doc_id, doc_title, text
        self.doc_tokens = [content_tokens(c["text"]) for c in chunks]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if chunks else 0.0
        self.tf = [Counter(t) for t in self.doc_tokens]
        df = Counter()
        for tokens in self.doc_tokens:
            df.update(set(tokens))
        n = max(1, len(chunks))
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tfidf_idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vectors = []
        for counts in self.tf:
            vec = {t: (1 + math.log(c)) * self.tfidf_idf.get(t, 0.0)
                   for t, c in counts.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.vectors.append({t: v / norm for t, v in vec.items()})

    def search(self, query, k=5, alpha=0.5):
        """alpha = BM25 weight; 1-alpha = TF-IDF weight."""
        q_tokens = content_tokens(query) or tokenize(query)
        if not q_tokens or not self.chunks:
            return []
        q_counts = Counter(q_tokens)
        q_vec = {t: (1 + math.log(c)) * self.tfidf_idf.get(t, math.log(len(self.chunks) + 1) + 1)
                 for t, c in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {t: v / q_norm for t, v in q_vec.items()}

        k1, b = 1.5, 0.75
        bm25, cosine = [], []
        for i in range(len(self.chunks)):
            score = 0.0
            for t in q_counts:
                f = self.tf[i].get(t, 0)
                if f:
                    denom = f + k1 * (1 - b + b * self.doc_len[i] / (self.avg_len or 1))
                    score += self.idf.get(t, 0.0) * (f * (k1 + 1)) / denom
            bm25.append(score)
            cosine.append(sum(q_vec[t] * self.vectors[i].get(t, 0.0) for t in q_vec))

        def normed(scores):
            hi = max(scores) if scores else 0.0
            return [s / hi if hi > 0 else 0.0 for s in scores]

        bm25_n, cos_n = normed(bm25), normed(cosine)
        fused = [alpha * bm25_n[i] + (1 - alpha) * cos_n[i]
                 for i in range(len(self.chunks))]
        order = sorted(range(len(self.chunks)), key=lambda i: -fused[i])
        results = []
        for rank, i in enumerate(order[:max(1, k)], start=1):
            if fused[i] <= 0:
                continue
            results.append({
                "rank": rank,
                "chunk_id": self.chunks[i]["id"],
                "doc_id": self.chunks[i]["doc_id"],
                "doc_title": self.chunks[i]["doc_title"],
                "text": self.chunks[i]["text"],
                "score": round(fused[i], 4),
                "bm25": round(bm25[i], 4),
                "cosine": round(cosine[i], 4),
            })
        return results


# ---------------------------------------------------------------- evaluation
def _normalise_docs(raw_docs):
    docs = []
    for i, d in enumerate((raw_docs or [])[:MAX_DOCS]):
        if isinstance(d, str):
            title, text = f"Document {i + 1}", d
        else:
            title = str(d.get("title") or f"Document {i + 1}")[:120]
            text = str(d.get("text") or "")
        text = text[:MAX_DOC_CHARS].strip()
        if text:
            docs.append({"id": f"doc-{len(docs) + 1}", "title": title, "text": text})
    return docs


def _normalise_queries(raw):
    queries = []
    for q in (raw or [])[:MAX_QUERIES]:
        if isinstance(q, str):
            q = {"question": q}
        question = str(q.get("question") or "").strip()
        if not question:
            continue
        expected = q.get("expected_docs") or q.get("expected_doc") or []
        if isinstance(expected, str):
            expected = [expected]
        keywords = q.get("keywords") or []
        if isinstance(keywords, str):
            keywords = [k.strip() for k in keywords.split(",") if k.strip()]
        queries.append({
            "question": question[:500],
            "expected_docs": [str(e).strip() for e in expected if str(e).strip()],
            "keywords": [str(k).strip() for k in keywords if str(k).strip()][:20],
        })
    return queries


def _is_relevant(hit, expected_docs):
    if not expected_docs:
        return False
    wanted = {e.lower() for e in expected_docs}
    return hit["doc_id"].lower() in wanted or hit["doc_title"].lower() in wanted


def evaluate(payload):
    docs = _normalise_docs(payload.get("documents"))
    queries = _normalise_queries(payload.get("queries"))
    cfg = payload.get("config") or {}
    strategy = cfg.get("strategy", "recursive")
    if strategy not in ("fixed", "sentence", "paragraph", "recursive"):
        strategy = "recursive"
    chunk_size = int(cfg.get("chunk_size", 600))
    overlap = int(cfg.get("overlap", 80))
    top_k = max(1, min(int(cfg.get("top_k", 5)), 20))
    alpha = max(0.0, min(float(cfg.get("alpha", 0.5)), 1.0))

    if not docs:
        return {"error": "Add at least one document with text."}
    if not queries:
        return {"error": "Add at least one evaluation question."}

    started = time.perf_counter()
    chunks = []
    for doc in docs:
        for j, piece in enumerate(chunk_document(doc["text"], strategy, chunk_size, overlap)):
            chunks.append({
                "id": f"{doc['id']}#c{j + 1}", "doc_id": doc["id"],
                "doc_title": doc["title"], "text": piece,
            })
            if len(chunks) >= MAX_CHUNKS:
                break
    index = HybridIndex(chunks)
    index_ms = (time.perf_counter() - started) * 1000

    per_query, latencies = [], []
    for q in queries:
        t0 = time.perf_counter()
        hits = index.search(q["question"], k=top_k, alpha=alpha)
        latency = (time.perf_counter() - t0) * 1000
        latencies.append(latency)

        relevant_ranks = [h["rank"] for h in hits if _is_relevant(h, q["expected_docs"])]
        found_docs = {h["doc_id"] for h in hits if _is_relevant(h, q["expected_docs"])}
        expected_n = len({e.lower() for e in q["expected_docs"]})
        retrieved_text = " ".join(h["text"].lower() for h in hits)
        kw_found = [kw for kw in q["keywords"] if kw.lower() in retrieved_text]

        per_query.append({
            "question": q["question"],
            "expected_docs": q["expected_docs"],
            "keywords": q["keywords"],
            "hits": hits,
            "hit": bool(relevant_ranks),
            "recall_at_k": round(len(found_docs) / expected_n, 4) if expected_n else None,
            "precision_at_k": round(len(relevant_ranks) / top_k, 4) if expected_n else None,
            "reciprocal_rank": round(1.0 / relevant_ranks[0], 4) if relevant_ranks else 0.0,
            "keyword_coverage": round(len(kw_found) / len(q["keywords"]), 4) if q["keywords"] else None,
            "keywords_found": kw_found,
            "latency_ms": round(latency, 2),
        })

    def mean(key):
        vals = [p[key] for p in per_query if p[key] is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    labelled = [p for p in per_query if p["expected_docs"]]
    metrics = {
        "recall_at_k": mean("recall_at_k"),
        "precision_at_k": mean("precision_at_k"),
        "hit_rate": round(sum(1 for p in labelled if p["hit"]) / len(labelled), 4) if labelled else None,
        "mrr": round(sum(p["reciprocal_rank"] for p in labelled) / len(labelled), 4) if labelled else None,
        "keyword_coverage": mean("keyword_coverage"),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0,
        "p95_latency_ms": round(sorted(latencies)[min(len(latencies) - 1, int(0.95 * len(latencies)))], 2) if latencies else 0,
    }
    sizes = [len(c["text"]) for c in chunks]
    return {
        "config": {"strategy": strategy, "chunk_size": chunk_size,
                   "overlap": overlap, "top_k": top_k, "alpha": alpha},
        "corpus": {
            "documents": len(docs), "chunks": len(chunks),
            "avg_chunk_chars": round(sum(sizes) / len(sizes)) if sizes else 0,
            "min_chunk_chars": min(sizes) if sizes else 0,
            "max_chunk_chars": max(sizes) if sizes else 0,
            "vocabulary": len(index.idf),
            "index_ms": round(index_ms, 2),
        },
        "metrics": metrics,
        "queries": per_query,
        "chunk_preview": chunks[:12],
    }


def compare(payload):
    base = {"documents": payload.get("documents"), "queries": payload.get("queries")}
    a = evaluate({**base, "config": payload.get("config_a") or {}})
    if "error" in a:
        return a
    b = evaluate({**base, "config": payload.get("config_b") or {}})
    if "error" in b:
        return b
    deltas = {}
    for key in a["metrics"]:
        va, vb = a["metrics"][key], b["metrics"][key]
        deltas[key] = round(vb - va, 4) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
    return {"a": a, "b": b, "deltas": deltas}


def search_only(payload):
    """Single ad-hoc query against the corpus (the 'try it' box)."""
    docs = _normalise_docs(payload.get("documents"))
    if not docs:
        return {"error": "Add at least one document with text."}
    cfg = payload.get("config") or {}
    chunks = []
    for doc in docs:
        for j, piece in enumerate(chunk_document(
                doc["text"], cfg.get("strategy", "recursive"),
                int(cfg.get("chunk_size", 600)), int(cfg.get("overlap", 80)))):
            chunks.append({"id": f"{doc['id']}#c{j + 1}", "doc_id": doc["id"],
                           "doc_title": doc["title"], "text": piece})
    index = HybridIndex(chunks)
    t0 = time.perf_counter()
    hits = index.search(str(payload.get("query") or ""),
                        k=max(1, min(int(cfg.get("top_k", 5)), 20)),
                        alpha=max(0.0, min(float(cfg.get("alpha", 0.5)), 1.0)))
    return {"hits": hits, "chunks": len(chunks),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}


ROUTES = {"evaluate": evaluate, "compare": compare, "search": search_only}


class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"service": "raglens", "status": "ok",
                         "actions": sorted(ROUTES)})

    def do_POST(self):
        try:
            length = min(int(self.headers.get("Content-Length") or 0), 2_000_000)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._send(400, {"error": "Request body must be JSON."})
        route = ROUTES.get(str(payload.get("action") or "evaluate"))
        if not route:
            return self._send(404, {"error": "Unknown action."})
        try:
            result = route(payload)
        except Exception as exc:  # never leak a stack trace to visitors
            return self._send(500, {"error": f"Evaluation failed: {type(exc).__name__}"})
        self._send(400 if "error" in result else 200, result)

    def log_message(self, *args):
        pass
