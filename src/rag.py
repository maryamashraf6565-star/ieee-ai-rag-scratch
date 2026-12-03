import requests as req
import numpy as np

import chunk_handbook as chunker
from similarity import top_k

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"


def embed(texts, prefix):
    """nomic-embed-text expects a task prefix at the start of each text:
    'search_document: ' for chunks, 'search_query: ' for questions."""
    texts = [prefix + t for t in texts]
    r = req.post(f"{OLLAMA}/api/embed", json={"model": EMBED_MODEL, "input": texts})
    r.raise_for_status()
    return np.array(r.json()["embeddings"])


def ask_llm(prompt):
    r = req.post(f"{OLLAMA}/api/chat", json={
        "model": CHAT_MODEL, "stream": False,
        "messages": [{"role": "user","content": prompt}],
    })
    r.raise_for_status()
    return r.json()["message"]["content"]


def build_index():
    """Chunk the handbook and vectorize every chunk (convert text to numbers)."""
    chunks = chunker.chunking()
    chunk_vectors = embed(chunks, "search_document: ")
    np.save("chunk_vectors.npy", chunk_vectors)  # writes in binary, overwrites on re-run
    return chunks, chunk_vectors


def retrieve(question, chunks, chunk_vectors, k=3):
    """Return [(score, chunk_text), ...] for the k chunks closest to the question."""
    question_vector = embed([question], "search_query: ")[0]
    return [(score, chunks[i]) for i, score in top_k(question_vector, chunk_vectors, k)]


def answer(question, chunks, chunk_vectors, k=3):
    """Retrieve the top k chunks, then ask the LLM to answer from them only."""
    hits = retrieve(question, chunks, chunk_vectors, k)
    context = "\n\n---\n\n".join(chunk for _, chunk in hits)
    prompt = (
        "Answer the question using only the context below. "
        "If the answer is not in the context, say I don't know,can't give an answer.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )
    return ask_llm(prompt), hits
