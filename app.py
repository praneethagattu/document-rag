import os
import shutil
import time
from pathlib import Path
from typing import Optional
import hashlib
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
from PIL import Image
import pytesseract
from google import genai
from google.genai import types

import chromadb
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from openai import InternalServerError, OpenAI
from pydantic import BaseModel, Field
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

PROJECT_DIR = Path(__file__).resolve().parent
DOCS_DIR = PROJECT_DIR / "docs"
DOCS_DIR.mkdir(exist_ok=True)
load_dotenv(PROJECT_DIR / ".env")

app = FastAPI(title="doc-RAG API", version="0.3.0")

embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path=str(PROJECT_DIR / "chroma_db"))
collection = chroma_client.get_or_create_collection(
    name="doc_rag_phase2",
    metadata={"hnsw:space": "cosine"},
)
import time
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# L1: full query response cache -> key: (norm_query, top_k, source_filter, collection_count)
RESPONSE_CACHE: dict[tuple, dict] = {}
# L2: query embedding cache -> key: norm_query
QUERY_EMBED_CACHE: dict[str, list[float]] = {}


def get_cached_query_embedding(query: str) -> list[float]:
    key = " ".join(query.lower().split())
    if key not in QUERY_EMBED_CACHE:
        QUERY_EMBED_CACHE[key] = embedder.encode([query], normalize_embeddings=True)[0].tolist()
    return QUERY_EMBED_CACHE[key]

import numpy as np

# Each entry: {"vec": np.ndarray, "top_k": int, "source_filter": str | None, "count": int, "payload": dict}
SEMANTIC_CACHE: list[dict] = []
SEMANTIC_THRESHOLD = 0.92


def lookup_semantic_cache(
    query_vec: list[float],
    top_k: int,
    source_filter: str | None,
    doc_count: int,
) -> dict | None:
    q = np.array(query_vec, dtype=np.float32)
    best_sim = -1.0
    best_payload = None

    for entry in SEMANTIC_CACHE:
        if (
            entry["top_k"] == top_k
            and entry["source_filter"] == source_filter
            and entry["count"] == doc_count
        ):
            # Both vectors are L2-normalized, so dot product == cosine similarity
            sim = float(np.dot(q, entry["vec"]))
            if sim >= SEMANTIC_THRESHOLD and sim > best_sim:
                best_sim = sim
                best_payload = entry["payload"]

    return best_payload

def expand_queries(query: str, client: OpenAI, model: str) -> list[str]:
    """Generate up to 2 concise search variations to improve recall."""
    prompt = (
        "Rewrite the user's search query into 2 concise alternative search queries "
        "using synonyms or related technical terms. Return one query per line, no numbering.\n\n"
        f"Query: {query}"
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )
        raw = (resp.choices[0].message.content or "").strip().splitlines()
        variants = [line.strip("-•* \t") for line in raw if line.strip()]
        seen = {query.lower().strip()}
        expanded = [query]
        for v in variants:
            low = v.lower()
            if low not in seen:
                seen.add(low)
                expanded.append(v)
            if len(expanded) == 3:
                break
        return expanded
    except Exception:
        return [query]

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Question to ask over indexed documents")
    top_k: int = Field(default=3, ge=1, le=10)
    source_filter: Optional[str] = Field(default=None, description="Optional PDF filename filter")


class RetrievedChunk(BaseModel):
    source: str
    page: int
    similarity: float
    preview: str


class QueryResponse(BaseModel):
    answer: str
    retrieved_chunks: list[RetrievedChunk]
    latency_ms: float = 0.0
    cache_hit: str = "MISS"


class IngestResponse(BaseModel):
    filename: str
    pages: int
    chunks_indexed: int
class UrlIngestRequest(BaseModel):
    url: str = Field(..., min_length=4, description="Web page URL to fetch and index")


class MultiModalIngestResponse(BaseModel):
    source: str
    modality: str
    chunks_indexed: int
def store_chunks(
    source: str,
    modality: str,
    text: str,
    locator_label: str = "section",
    locator_value: str | int = 1,
) -> int:
    chunks = chunk_words(text)
    if not chunks:
        return 0

    source_hash = hashlib.md5(source.encode("utf-8")).hexdigest()[:8]
    ids = [f"{source_hash}_{modality}_{locator_value}_c{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "source": source,
            "modality": modality,
            locator_label: str(locator_value),
        }
        for _ in chunks
    ]
    embeddings = embedder.encode(chunks, normalize_embeddings=True).tolist()

    collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    return len(chunks)

def extract_image_content_with_gemini(image_path: Path) -> str:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="Missing LLM_API_KEY in .env")

    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }
    mime_type = mime_map.get(image_path.suffix.lower(), "image/png")

    client = genai.Client(api_key=api_key)
    vision_model = os.getenv("VISION_MODEL") or os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

    prompt = (
        "Extract all visible text verbatim from this image. "
        "If there are diagrams, charts, UI elements, or code blocks, also provide a clear, "
        "factual summary of what they show so the content is searchable."
    )

    try:
        response = client.models.generate_content(
            model=vision_model,
            contents=[
                types.Part.from_bytes(data=image_path.read_bytes(), mime_type=mime_type),
                prompt,
            ],
        )
        return (response.text or "").strip()
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini vision extraction failed: {exc}",
        ) from exc
def extract_clean_web_text(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")

    try:
        resp = requests.get(url, timeout=15, headers={"User-Agent": "doc-RAG/0.4"})
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch URL: {exc}") from exc

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()

    lines = [line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()]
    return "\n".join(lines)


@app.post("/ingest/url", response_model=MultiModalIngestResponse)
def ingest_url_endpoint(req: UrlIngestRequest) -> MultiModalIngestResponse:
    text = extract_clean_web_text(req.url)
    count = store_chunks(
        source=req.url,
        modality="web",
        text=text,
        locator_label="url",
        locator_value=req.url,
    )
    if count == 0:
        raise HTTPException(status_code=422, detail="No readable text extracted from the web page.")
    return MultiModalIngestResponse(source=req.url, modality="web", chunks_indexed=count)


@app.post("/ingest/image", response_model=MultiModalIngestResponse)
async def ingest_image_endpoint(file: UploadFile = File(...)) -> MultiModalIngestResponse:
    allowed_exts = {".png", ".jpg", ".jpeg", ".webp"}
    ext = Path(file.filename or "").suffix.lower()
    if ext not in allowed_exts:
        raise HTTPException(status_code=400, detail="Supported images: .png, .jpg, .jpeg, .webp")

    img_dir = DOCS_DIR / "images"
    img_dir.mkdir(exist_ok=True)
    safe_name = Path(file.filename).name
    dest_path = img_dir / safe_name

    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    extracted_text = extract_image_content_with_gemini(dest_path)
    if not extracted_text:
        raise HTTPException(status_code=422, detail="No text or content extracted from image.")

    count = store_chunks(
        source=safe_name,
        modality="image",
        text=extracted_text,
        locator_label="image",
        locator_value=safe_name,
    )
    return MultiModalIngestResponse(source=safe_name, modality="image", chunks_indexed=count)
def chunk_words(text: str, chunk_words_len: int = 120, overlap_words: int = 25) -> list[str]:
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_words_len
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_words_len - overlap_words
    return chunks


def index_pdf_file(pdf_path: Path) -> tuple[int, int]:
    reader = PdfReader(str(pdf_path))
    all_chunks, all_metadatas, all_ids = [], [], []

    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for chunk_idx, chunk in enumerate(chunk_words(page_text)):
            all_chunks.append(chunk)
            all_metadatas.append({"source": pdf_path.name, "page": page_idx})
            all_ids.append(f"{pdf_path.name}_p{page_idx}_c{chunk_idx}")

    if all_chunks:
        embeddings = embedder.encode(all_chunks, normalize_embeddings=True).tolist()
        collection.upsert(
            ids=all_ids,
            documents=all_chunks,
            embeddings=embeddings,
            metadatas=all_metadatas,
        )

    return len(reader.pages), len(all_chunks)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "indexed_chunks": collection.count()}


@app.post("/ingest/pdf", response_model=IngestResponse)
async def ingest_pdf_endpoint(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    safe_name = Path(file.filename).name
    dest_path = DOCS_DIR / safe_name

    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    pages, chunks_count = index_pdf_file(dest_path)
    if chunks_count == 0:
        raise HTTPException(
            status_code=422,
            detail="No extractable text found in PDF (scanned image PDFs need OCR in Phase 4).",
        )

    return IngestResponse(filename=safe_name, pages=pages, chunks_indexed=chunks_count)



@app.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest) -> QueryResponse:
    t_start = time.perf_counter()
    if collection.count() == 0:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Call POST /ingest first.")

    norm_q = " ".join(req.query.lower().split())
    l1_key = (norm_q, req.top_k, req.source_filter, collection.count())
    if l1_key in RESPONSE_CACHE:
        cached = RESPONSE_CACHE[l1_key]
        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return QueryResponse(
            answer=cached["answer"],
            retrieved_chunks=cached["retrieved_chunks"],
            latency_ms=elapsed_ms,
            cache_hit="L1_RESPONSE",
        )

    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="Missing LLM_API_KEY in .env")

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
    )
    model_name = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")

    queries_to_search = expand_queries(req.query, client, model_name)
    where_clause = {"source": req.source_filter} if req.source_filter else None
    candidate_k = max(req.top_k * 3, 9)

    candidates: dict[str, dict] = {}
    for q_variant in queries_to_search:
        q_vec = get_cached_query_embedding(q_variant)
        res = collection.query(
            query_embeddings=[q_vec],
            n_results=candidate_k,
            where=where_clause,
        )
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            if doc not in candidates:
                candidates[doc] = {
                    "doc": doc,
                    "meta": meta,
                    "vector_sim": round(1.0 - float(dist), 4),
                }

    cand_list = list(candidates.values())
    pairs = [[req.query, item["doc"]] for item in cand_list]
    rerank_scores = reranker.predict(pairs)

    for item, r_score in zip(cand_list, rerank_scores):
        item["rerank_score"] = float(r_score)

    cand_list.sort(key=lambda x: x["rerank_score"], reverse=True)
    top_items = cand_list[: req.top_k]

    context_blocks = []
    retrieved_items = []
    for item in top_items:
        meta = item["meta"]
        source = meta.get("source", "unknown")
        locator = meta.get("page") or meta.get("url") or meta.get("image") or "1"
        tag = f"[{source} | {locator}]"
        context_blocks.append(f"{tag}\n{item['doc']}")
        retrieved_items.append(
            RetrievedChunk(
                source=source,
                page=int(locator) if str(locator).isdigit() else 1,
                similarity=round(item["rerank_score"], 4),
                preview=item["doc"][:160],
            )
        )

    context_text = "\n\n---\n\n".join(context_blocks)
    prompt = f"""Use ONLY the context below to answer the question.
Cite the source and location (e.g., [file.pdf | 2]) for each fact you use.
If the answer is not explicitly in the context, reply: "I don't have enough information in the provided documents."

Context:
{context_text}

Question: {req.query}
"""

    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            answer_text = resp.choices[0].message.content or ""
            RESPONSE_CACHE[l1_key] = {
                "answer": answer_text,
                "retrieved_chunks": retrieved_items,
            }
            elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
            return QueryResponse(
                answer=answer_text,
                retrieved_chunks=retrieved_items,
                latency_ms=elapsed_ms,
                cache_hit="MISS",
            )
        except InternalServerError:
            if attempt == 2:
                raise HTTPException(status_code=503, detail="Upstream LLM provider temporarily unavailable.")
            time.sleep(1.5 * (attempt + 1))
    