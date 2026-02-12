# DocChat — Local RAG Chat App

A minimal agentic chat app that answers questions from your local documents
using **Ollama** (`qwen3-embedding` + `qwen3`).

---

## Prerequisites

- Python 3.11+
- Ollama running locally (`http://localhost:11434`)
- Models pulled:
  ```bash
  ollama pull qwen3
  ollama pull qwen3-embedding
  ```

---

## Setup

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Create your documents folder and drop in .txt / .pdf files
mkdir -p documents
cp /path/to/your/files/*.pdf documents/
cp /path/to/your/files/*.txt documents/

# 3. Start the backend
python -m uvicorn backend:app --reload --port 8000

# 4. Open the frontend
open index.html
# or just double-click index.html in your file manager
```

---

## Configuration (environment variables)

| Variable        | Default                   | Description                      |
|-----------------|---------------------------|----------------------------------|
| `DOCS_FOLDER`   | `./documents`             | Path to your documents folder    |
| `OLLAMA_URL`    | `http://localhost:11434`  | Ollama server URL                |
| `EMBED_MODEL`   | `qwen3-embedding`         | Embedding model name             |
| `CHAT_MODEL`    | `qwen3`                   | Chat model name                  |
| `CHUNK_SIZE`    | `500`                     | Characters per chunk             |
| `CHUNK_OVERLAP` | `100`                     | Overlap between chunks           |
| `TOP_K`         | `5`                       | Number of chunks to retrieve     |

Example with custom settings:
```bash
DOCS_FOLDER=~/my-notes CHAT_MODEL=qwen3:14b python -m uvicorn backend:app --port 8000
```

---

## How it works

```
Documents (.txt/.pdf)
       │
       ▼
  [Chunking]  (500 chars, 100 overlap)
       │
       ▼
  [Embedding] (qwen3-embedding via Ollama)
       │
       ▼
  In-memory vector store
       │
  ─────────────────────────────────
  User asks a question
       │
       ▼
  [Embed query] (qwen3-embedding)
       │
       ▼
  [Cosine similarity search] → top-5 chunks
       │
       ▼
  [Prompt qwen3] with context + question
       │
       ▼
  Streamed answer in the UI
```

---

## UI Features

- Real-time streaming responses
- Source citations on every answer
- Multi-turn conversation history
- Re-index documents without restarting
- Live backend status in sidebar