# TranscriptLab — Local YouTube RAG

Chat with YouTube video transcripts fully locally using **LangChain**, **FAISS**, **Ollama**, **FastAPI**, and **React (Vite)**. No external LLM API keys required.

## Features

- **Local RAG pipeline**: Fetches YouTube captions, chunks transcripts with start/end timestamps, embeds locally with Ollama, and stores vectors in FAISS.
- **Persistent per-video cache**: Indexes, metadata, and timestamped chunks are saved under `.rag_cache/<video_id>/` so reloading a video is instant.
- **Grounded Q&A with timestamp citations**: Answers are restricted to retrieved transcript excerpts, with collapsible source cards linking directly to `?t=<seconds>` on YouTube.
- **MMR or similarity retrieval**: Choose between diverse Maximal Marginal Relevance (`mmr`, default) or standard `similarity` search, plus configurable `top_k`, chunk size/overlap, and temperature.
- **Map-reduce video summarization**: One-click **Summarize** processes batched transcript sections instead of relying on top-`k` retrieval.
- **Ollama model discovery**: Automatically lists locally installed embedding and chat models and lets you toggle Qwen3 reasoning/thinking output.
- **Accessible React UI**: System-aware light/dark theme toggle, responsive sidebar drawer, IME-safe Enter-to-submit, and live status announcements.

## Architecture

```text
React (Vite, :5173)  ──/api proxy──▶  FastAPI (:8000)  ──▶  rag_service.py
                                                               ├── YouTubeTranscriptApi
                                                               ├── FAISS (.rag_cache/)
                                                               └── Ollama (:11434)
```

### Project Structure

```text
.
├── pyproject.toml
├── src/
│   └── rag_with_langchain/
│       ├── api.py          # FastAPI routes and CORS config
│       ├── rag_service.py  # Reusable transcript, FAISS caching, Q&A, and summary logic
│       ├── main.py         # Standalone script (independent from api.py / rag_service.py)
│       └── __init__.py
└── frontend/
    ├── index.html
    ├── vite.config.js      # Dev server proxy (/api -> http://127.0.0.1:8000)
    └── src/
        ├── App.jsx
        ├── api.js
        ├── index.css
        └── components/
            ├── ChatMessage.jsx
            └── Sidebar.jsx
```

> **Note:** `main.py` is kept as a standalone learning script and is not imported by `api.py` or `rag_service.py`.

## Prerequisites

- **Python** `>= 3.12`
- **[uv](https://docs.astral.sh/uv/)** for Python dependency management
- **Node.js** (with `npm`) for the React frontend
- **[Ollama](https://ollama.com/)** running locally on `http://127.0.0.1:11434`

Pull the default Ollama models:

```bash
ollama pull mxbai-embed-large:latest
ollama pull qwen3:1.7b
```

## Quick Start

### 1. Install dependencies

From the project root:

```bash
uv sync
npm --prefix frontend install
```

### 2. Start the FastAPI backend

```bash
uv run uvicorn rag_with_langchain.api:app --reload
```

- API base URL: `http://127.0.0.1:8000`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

### 3. Start the React frontend

In a second terminal:

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173`, paste any YouTube URL or 11-character video ID (e.g. `Gfr50f6ZBvo`), click **Index & Open**, and start asking questions.

### Optional: Run the standalone script

```bash
uv run python src/rag_with_langchain/main.py
```

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Returns backend status, Ollama connectivity, installed models, and defaults |
| `GET` | `/api/videos` | Lists locally cached videos from `.rag_cache/` |
| `POST` | `/api/videos/index` | Fetches transcript, chunks with timestamps, embeds, and caches FAISS index |
| `DELETE` | `/api/videos/{video_id}` | Removes a video's cached index and metadata |
| `POST` | `/api/chat` | Runs RAG retrieval + generation and returns answer, optional reasoning, and timestamped sources |
| `POST` | `/api/summarize` | Generates a map-reduce summary across batched transcript chunks |

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "video_id": "Gfr50f6ZBvo",
    "question": "Is nuclear fusion discussed in this video?",
    "search_type": "mmr",
    "top_k": 4
  }'
```

## Defaults & Configuration

Defined in `src/rag_with_langchain/rag_service.py`:

| Setting | Default | Notes |
| --- | --- | --- |
| Embedding model | `mxbai-embed-large:latest` | Used when indexing and querying FAISS |
| Chat model | `qwen3:1.7b` | Select any other Ollama chat model in the UI |
| Chunk size | `1000` chars | Valid range: `200`–`4000` |
| Chunk overlap | `150` chars | Must be smaller than `chunk_size` |
| Retrieval type | `mmr` | `mmr` (diverse) or `similarity` |
| `top_k` | `4` | Valid range: `1`–`12` (UI slider: `1`–`10`) |
| Temperature | `0.2` | Valid range: `0.0`–`1.5` |
| Reasoning | `false` | Passed to `ChatOllama(..., reasoning=...)` |
| Transcript language | `["en"]` | Configurable via `POST /api/videos/index` |

## Frontend Scripts

Run from `frontend/`:

```bash
npm run dev      # Start Vite dev server on :5173
npm run build    # Build production bundle into frontend/dist/
npm run preview  # Preview the production build
npm run lint     # Lint with oxlint
```

## Notes & Limitations

- Only YouTube videos with accessible captions (default: English) can be indexed.
- For very long videos, map-reduce summarization caps at **10 evenly sampled sections** to keep local inference responsive.
- Local FAISS indexes are loaded with `allow_dangerous_deserialization=True` (pickle). Only load `.rag_cache/` indexes generated by your own machine.
- Switching the embedding model for an already cached video requires checking **Force re-index** (or deleting the cached entry first).
- The `pyproject.toml` name is currently `rag-with-langchain` and the UI title is `TranscriptLab`; update both if you rename the project.
