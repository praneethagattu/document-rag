import os
from importlib import import_module
from pathlib import Path
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

try:
    SentenceTransformer = import_module("sentence_transformers").SentenceTransformer
except ModuleNotFoundError as exc:
    if exc.name != "sentence_transformers":
        raise
    raise RuntimeError(
        "Missing dependency. Install it with: "
        "python -m pip install sentence-transformers"
    ) from exc

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

# 1. LOAD & CHUNK
def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]

with (PROJECT_DIR / "notes.txt").open("r", encoding="utf-8") as f:
    raw_text = f.read()

chunks = chunk_text(raw_text)
print(f"Created {len(chunks)} chunks.\n")

# 2. EMBED (Local bi-encoder model, 384-dim vectors)
embedder = SentenceTransformer("all-MiniLM-L6-v2")
chunk_embeddings = embedder.encode(chunks, normalize_embeddings=True)

# 3. RETRIEVE (Cosine similarity via dot product on normalized vectors)
def retrieve(query: str, top_k: int = 3) -> list[tuple[float, str]]:
    query_vec = embedder.encode([query], normalize_embeddings=True)[0]
    scores = np.dot(chunk_embeddings, query_vec)
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[i]), chunks[i]) for i in top_indices]

# 4. AUGMENT & GENERATE
def answer_question(query: str) -> str:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing API key. Set LLM_API_KEY (or OPENAI_API_KEY) in "
            f"{PROJECT_DIR / '.env'} or in the environment."
        )

    client = OpenAI(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
    )
    retrieved = retrieve(query, top_k=3)

    print("--- Retrieved Chunks ---")
    for score, chunk in retrieved:
        print(f"[Score: {score:.3f}] {chunk[:120]}...")

    context = "\n\n---\n\n".join(chunk for _, chunk in retrieved)
    prompt = f"""Use ONLY the context below to answer the question.
If the answer is not explicitly supported by the context, reply: "I don't have enough information in the provided documents."

Context:
{context}

Question: {query}
"""
    response = client.chat.completions.create(
        model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    q = input("\nAsk a question about notes.txt: ")
    print("\n--- Answer ---")
    try:
        print(answer_question(q))
    except RuntimeError as exc:
        print(exc)