"""
RAG Chat Backend — FastAPI + Ollama (qwen3-embedding + qwen3)
Reads .txt and .pdf docs from a local folder, embeds them, answers questions.
"""

import os
import json
import math
import httpx
import asyncio
import pathlib
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# ─── Config ────────────────────────────────────────────────────────────────────

DOCS_FOLDER   = os.getenv("DOCS_FOLDER", "./documents")
OLLAMA_URL    = os.getenv("OLLAMA_URL",  "http://192.168.0.126:11434")
EMBED_MODEL   = os.getenv("EMBED_MODEL", "qwen3-embedding")
CHAT_MODEL    = os.getenv("CHAT_MODEL",  "qwen3:8b")
CHUNK_SIZE    = int(os.getenv("CHUNK_SIZE",  "500"))    # chars per chunk
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))  # overlap chars
TOP_K         = int(os.getenv("TOP_K", "5"))            # chunks to retrieve

# ─── In-memory vector store ────────────────────────────────────────────────────

vector_store: list[dict] = []   # [{text, source, embedding: list[float]}]

# ─── Helpers ───────────────────────────────────────────────────────────────────

def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end].strip())
        start += size - overlap
    return [c for c in chunks if len(c) > 30]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b + 1e-10)


async def get_embedding(text: str) -> list[float]:
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": text},
        )
        resp.raise_for_status()
        data = resp.json()
        # Ollama returns embeddings as list[list[float]] for batch, list[float] for single
        emb = data.get("embeddings") or data.get("embedding")
        if isinstance(emb[0], list):
            return emb[0]
        return emb


def read_txt(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def read_pdf(path: pathlib.Path) -> str:
    try:
        import pypdf
        reader = pypdf.PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except ImportError:
        raise RuntimeError("pypdf not installed — run: pip install pypdf")


# ─── Ingestion ─────────────────────────────────────────────────────────────────

async def ingest_documents():
    global vector_store
    vector_store = []

    folder = pathlib.Path(DOCS_FOLDER)
    if not folder.exists():
        print(f"[WARN] Documents folder '{DOCS_FOLDER}' not found. Creating it...")
        folder.mkdir(parents=True, exist_ok=True)
        return

    files = list(folder.rglob("*.txt")) + list(folder.rglob("*.pdf"))
    if not files:
        print(f"[WARN] No .txt or .pdf files found in '{DOCS_FOLDER}'")
        return

    print(f"[INFO] Ingesting {len(files)} file(s)…")
    total_chunks = 0

    for fpath in files:
        try:
            if fpath.suffix.lower() == ".pdf":
                text = read_pdf(fpath)
            else:
                text = read_txt(fpath)

            chunks = chunk_text(text)
            print(f"  → {fpath.name}: {len(chunks)} chunks")

            for chunk in chunks:
                emb = await get_embedding(chunk)
                vector_store.append({"text": chunk, "source": fpath.name, "embedding": emb})
                total_chunks += 1

        except Exception as e:
            print(f"  [ERROR] {fpath.name}: {e}")

    print(f"[INFO] Ingestion complete — {total_chunks} chunks stored.")


def retrieve(query_embedding: list[float], k: int = TOP_K) -> list[dict]:
    scored = [
        {**item, "score": cosine_similarity(query_embedding, item["embedding"])}
        for item in vector_store
    ]
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]


# ─── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="RAG Chat API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    await ingest_documents()


# ─── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    question: str
    history: list[dict] = []   # [{"role": "user"|"assistant", "content": str}]


class ReindexRequest(BaseModel):
    folder: str | None = None


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "docs_folder": DOCS_FOLDER,
        "chunks_loaded": len(vector_store),
        "embed_model": EMBED_MODEL,
        "chat_model": CHAT_MODEL,
    }


@app.post("/reindex")
async def reindex(req: ReindexRequest = ReindexRequest()):
    global DOCS_FOLDER
    if req.folder:
        DOCS_FOLDER = req.folder
    await ingest_documents()
    return {"status": "ok", "chunks_loaded": len(vector_store)}


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty.")

    # 1. Embed query
    try:
        q_emb = await get_embedding(req.question)
    except Exception as e:
        raise HTTPException(502, f"Embedding failed: {e}")

    # 2. Retrieve relevant chunks
    results = retrieve(q_emb)
    context_parts = []
    for r in results:
        context_parts.append(f"[Source: {r['source']}]\n{r['text']}")
    context = "\n\n---\n\n".join(context_parts)

    # 3. Build prompt
    system_prompt = (
        "You are a helpful assistant that answers questions based on the provided document excerpts. "
        "Always ground your answer in the context. If the answer is not found in the context, say so clearly. "
        "Be concise and accurate."
    )
    user_message = f"Context from documents:\n\n{context}\n\n---\n\nQuestion: {req.question}"

    messages = [{"role": "system", "content": system_prompt}]
    for h in req.history[-6:]:   # keep last 3 turns
        messages.append(h)
    messages.append({"role": "user", "content": user_message})

    # 4. Stream response from Ollama
    async def generate() -> AsyncGenerator[str, None]:
        sources = list({r["source"] for r in results})
        # First, emit sources as a metadata event
        yield f"data: {json.dumps({'type': 'sources', 'sources': sources})}\n\n"

        try:
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream(
                    "POST",
                    f"{OLLAMA_URL}/api/chat",
                    json={"model": CHAT_MODEL, "messages": messages, "stream": True},
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                            token = chunk.get("message", {}).get("content", "")
                            if token:
                                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
                            if chunk.get("done"):
                                yield f"data: {json.dumps({'type': 'done'})}\n\n"
                        except json.JSONDecodeError:
                            pass
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)})}\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/status")
async def status():
    sources = list({item["source"] for item in vector_store})
    return {
        "chunks": len(vector_store),
        "sources": sorted(sources),
        "docs_folder": DOCS_FOLDER,
    }