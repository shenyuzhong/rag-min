import os
import textwrap
import requests
import numpy as np
import faiss

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://172.30.32.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-r1:8b")
PDF_PATH = os.getenv("PDF_PATH", "docs.pdf")

# -----------------------------
# 1) Load PDF text
# -----------------------------
def load_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    parts = []
    for i, page in enumerate(reader.pages):
        txt = page.extract_text() or ""
        # Keep a simple page marker so we can cite later
        parts.append(f"\n\n[PAGE {i+1}]\n{txt}")
    return "".join(parts)

# -----------------------------
# 2) Chunk text (simple + effective)
# -----------------------------
def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200):
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end == len(text):
            break
    return chunks

# -----------------------------
# 3) Build FAISS index
# -----------------------------
def build_index(chunks, embedder):
    embs = embedder.encode(chunks, normalize_embeddings=True)
    embs = np.asarray(embs, dtype=np.float32)
    index = faiss.IndexFlatIP(embs.shape[1])  # cosine via normalized + inner product
    index.add(embs)
    return index, embs

# -----------------------------
# 4) Retrieve top-k chunks
# -----------------------------
def retrieve(query: str, chunks, embedder, index, k: int = 4):
    q = embedder.encode([query], normalize_embeddings=True).astype(np.float32)
    scores, ids = index.search(q, k)
    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx == -1:
            continue
        results.append((float(score), idx, chunks[idx]))
    return results

# -----------------------------
# 5) Call Ollama (HTTP API)
# -----------------------------
def ollama_generate(prompt: str) -> str:
    url = f"{OLLAMA_BASE_URL}/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.2},
    }
    r = requests.post(url, json=payload, timeout=300)
    r.raise_for_status()
    return r.json().get("response", "").strip()

# -----------------------------
# Main
# -----------------------------
def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

    print("Loading PDF...")
    text = load_pdf_text(PDF_PATH)

    print("Chunking...")
    chunks = chunk_text(text, chunk_size=1200, overlap=200)

    print("Embedding + indexing (first run may download embedding model)...")
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    index, _ = build_index(chunks, embedder)

 #  question = "Summarize the main safety rules mentioned in the document."
    question = "What are the naming convention for C++ programming in Unreal Engine 5? Provide detailed explanation."  # Example question - change as needed
    print("\nQUESTION:", question)

    top = retrieve(question, chunks, embedder, index, k=4)

    # Build a strict, citation-friendly prompt
    context = "\n\n---\n\n".join([f"[CHUNK {i+1} | score={s:.3f}]\n{c}" for i, (s, _, c) in enumerate(top)])
    prompt = textwrap.dedent(f"""
    You are a careful assistant.
    Answer ONLY using the CONTEXT below. If the answer is not in the context, say:
    "I don't know based on the provided document."

    In your answer, include citations like (PAGE X) when possible.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """).strip()

    answer = ollama_generate(prompt)
    print("\nANSWER:\n", answer)

    print("\nRETRIEVED CHUNKS (for debugging):")
    for rank, (score, idx, chunk) in enumerate(top, 1):
        preview = chunk[:250].replace("\n", " ")
        print(f"{rank}. score={score:.3f} chunk_id={idx} preview={preview}...")

if __name__ == "__main__":
    main()