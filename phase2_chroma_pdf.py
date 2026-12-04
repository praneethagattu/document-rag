import os
import time
from pathlib import Path
import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from openai import OpenAI, InternalServerError
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

# 1. INITIALIZE LOCAL EMBEDDER & PERSISTENT VECTOR DB
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path=str(PROJECT_DIR / "chroma_db"))
collection = chroma_client.get_or_create_collection(
    name="doc_rag_phase2",
    metadata={"hnsw:space": "cosine"},  # Use cosine similarity directly
)

# 2. CLEAN WORD-BOUNDARY CHUNKER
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

# 3. INGEST PDF WITH METADATA (SOURCE + PAGE NUMBER)
def ingest_pdf(pdf_path: Path) -> int:
    reader = PdfReader(str(pdf_path))
    all_chunks, all_metadatas, all_ids = [], [], []

    for page_idx, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_chunks = chunk_words(page_text)
        for chunk_idx, chunk in enumerate(page_chunks):
            all_chunks.append(chunk)
            all_metadatas.append({"source": pdf_path.name, "page": page_idx})
            all_ids.append(f"{pdf_path.name}_p{page_idx}_c{chunk_idx}")

    if not all_chunks:
        print(f"No selectable text found in {pdf_path.name} (might be a scanned image PDF).")
        return 0

    embeddings = embedder.encode(all_chunks, normalize_embeddings=True).tolist()
    collection.upsert(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas,
    )
    print(f"Indexed {len(all_chunks)} chunks from {pdf_path.name} ({len(reader.pages)} pages).")
    return len(all_chunks)

# 4. RETRIEVE & GENERATE WITH CITATIONS
def ask(query: str, top_k: int = 3, source_filter: str | None = None) -> str:
    query_vec = embedder.encode([query], normalize_embeddings=True).tolist()
    where_clause = {"source": source_filter} if source_filter else None

    results = collection.query(
        query_embeddings=query_vec,
        n_results=top_k,
        where=where_clause,
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]  # Chroma returns cosine distance (0 = identical)

    if not docs:
        return "No documents indexed yet."

    print("\n--- Retrieved Chunks ---")
    context_blocks = []
    for doc, meta, dist in zip(docs, metas, distances):
        similarity = 1.0 - dist
        tag = f"[{meta['source']} | Page {meta['page']}]"
        print(f"[Sim: {similarity:.3f}] {tag} {doc[:100]}...")
        context_blocks.append(f"{tag}\n{doc}")

    context = "\n\n---\n\n".join(context_blocks)
    prompt = f"""Use ONLY the context below to answer the question.
Cite the source file and page number (e.g., [file.pdf | Page 2]) for each fact you use.
If the answer is not explicitly in the context, reply: "I don't have enough information in the provided documents."

Context:
{context}

Question: {query}
"""
    client = OpenAI(
        api_key=os.getenv("LLM_API_KEY"),
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
    )
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            return resp.choices[0].message.content
        except InternalServerError:
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))

if __name__ == "__main__":
    docs_dir = PROJECT_DIR / "docs"
    docs_dir.mkdir(exist_ok=True)

    pdfs = list(docs_dir.glob("*.pdf"))
    if not pdfs:
        print(f"Drop at least one .pdf file into {docs_dir} and run again!")
    else:
        for pdf in pdfs:
            ingest_pdf(pdf)
        q = input("\nAsk a question about your PDF(s): ")
        print("\n--- Answer ---")
        print(ask(q))