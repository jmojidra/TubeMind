from __future__ import annotations

import json
import re
import shutil
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from youtube_transcript_api import (
    CouldNotRetrieveTranscript,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
    YouTubeTranscriptApiException,
)

DEFAULT_EMBED_MODEL = "mxbai-embed-large:latest"
DEFAULT_LLM_MODEL = "qwen3:1.7b"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
DEFAULT_TOP_K = 4
OLLAMA_TAGS_URL = "http://127.0.0.1:11434/api/tags"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_ROOT / ".rag_cache"

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


class RagServiceError(Exception):
    """Domain error with an HTTP-friendly status code."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class _LoadedStore:
    embed_model: str
    vector_store: FAISS


_cache_lock = threading.Lock()
_loaded_stores: dict[str, _LoadedStore] = {}


def extract_video_id(value: str) -> str:
    """Extract an 11-character YouTube video ID from a URL or raw ID."""
    raw = value.strip()
    if not raw:
        raise RagServiceError("Please enter a YouTube URL or video ID.", status_code=400)

    if _VIDEO_ID_RE.match(raw):
        return raw

    if not raw.startswith(("http://", "https://")):
        raw_with_scheme = f"https://{raw}"
    else:
        raw_with_scheme = raw

    parsed = urlparse(raw_with_scheme)
    host = parsed.netloc.lower().removeprefix("www.").removeprefix("m.")

    candidate: str | None = None
    if host == "youtu.be":
        candidate = parsed.path.lstrip("/").split("/")[0]
    elif host in {"youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [None])[0]
        elif parsed.path.startswith(("/embed/", "/shorts/", "/live/", "/v/")):
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2:
                candidate = parts[1]

    if candidate and _VIDEO_ID_RE.match(candidate):
        return candidate

    raise RagServiceError(
        "Could not find a valid 11-character YouTube video ID. Paste a URL like "
        "https://www.youtube.com/watch?v=Gfr50f6ZBvo or the ID itself.",
        status_code=400,
    )


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _video_dir(video_id: str) -> Path:
    return CACHE_DIR / video_id


def _build_timestamped_chunks(
    snippets: list[Any],
    video_id: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Group transcript snippets into overlapping chunks preserving start/end times."""
    normalized: list[tuple[str, float, float]] = []
    for snippet in snippets:
        text = " ".join(str(snippet.text).split())
        if not text:
            continue
        start = float(getattr(snippet, "start", 0.0))
        duration = float(getattr(snippet, "duration", 0.0))
        normalized.append((text, start, start + max(0.0, duration)))

    if not normalized:
        raise RagServiceError("The video transcript is empty.", status_code=422)

    chunks: list[Document] = []
    idx = 0
    total = len(normalized)

    while idx < total:
        parts: list[str] = []
        char_len = 0
        chunk_start = normalized[idx][1]
        chunk_end = normalized[idx][2]
        j = idx

        while j < total:
            seg_text, _, seg_end = normalized[j]
            added = len(seg_text) + (1 if parts else 0)
            if parts and char_len + added > chunk_size:
                break
            parts.append(seg_text)
            char_len += added
            chunk_end = seg_end
            j += 1

        chunks.append(
            Document(
                page_content=" ".join(parts),
                metadata={
                    "video_id": video_id,
                    "start": round(chunk_start, 2),
                    "end": round(chunk_end, 2),
                    "chunk_index": len(chunks),
                },
            )
        )

        if j >= total:
            break

        # Walk backward to keep approximately chunk_overlap characters of context.
        overlap_chars = 0
        next_idx = j
        while next_idx > idx + 1 and overlap_chars < chunk_overlap:
            next_idx -= 1
            overlap_chars += len(normalized[next_idx][0]) + 1

        idx = max(idx + 1, next_idx)

    return chunks


def _fetch_transcript(video_id: str, languages: list[str]) -> tuple[list[Any], str]:
    api = YouTubeTranscriptApi()
    try:
        transcript = api.fetch(video_id, languages=languages)
    except TranscriptsDisabled as exc:
        raise RagServiceError(
            f"Captions are disabled for video '{video_id}'.", status_code=422
        ) from exc
    except NoTranscriptFound as exc:
        raise RagServiceError(
            f"No transcript found for video '{video_id}' in languages: {', '.join(languages)}.",
            status_code=422,
        ) from exc
    except VideoUnavailable as exc:
        raise RagServiceError(
            f"Video '{video_id}' is unavailable or private.", status_code=404
        ) from exc
    except CouldNotRetrieveTranscript as exc:
        raise RagServiceError(
            f"Could not retrieve transcript for video '{video_id}': {exc}",
            status_code=502,
        ) from exc
    except YouTubeTranscriptApiException as exc:
        raise RagServiceError(
            f"YouTube transcript error for '{video_id}': {exc}", status_code=502
        ) from exc

    language_code = getattr(transcript, "language_code", languages[0] if languages else "en")
    return list(transcript.snippets), str(language_code)


def read_video_meta(video_id: str) -> dict[str, Any] | None:
    meta_path = _video_dir(video_id) / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        return json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def list_indexed_videos() -> list[dict[str, Any]]:
    if not CACHE_DIR.is_dir():
        return []
    videos: list[dict[str, Any]] = []
    for entry in CACHE_DIR.iterdir():
        if not entry.is_dir():
            continue
        meta = read_video_meta(entry.name)
        if meta:
            videos.append(meta)
    videos.sort(key=lambda item: item.get("indexed_at", ""), reverse=True)
    return videos


def index_video(
    url_or_id: str,
    *,
    embed_model: str = DEFAULT_EMBED_MODEL,
    languages: list[str] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    force_reindex: bool = False,
) -> dict[str, Any]:
    """Fetch, chunk, embed, and cache a YouTube video's transcript in FAISS."""
    video_id = extract_video_id(url_or_id)
    langs = languages or ["en"]
    vdir = _video_dir(video_id)

    if not force_reindex:
        existing_meta = read_video_meta(video_id)
        if (
            existing_meta
            and (vdir / "faiss_index").is_dir()
            and existing_meta.get("embed_model") == embed_model
            and existing_meta.get("chunk_size") == chunk_size
            and existing_meta.get("chunk_overlap") == chunk_overlap
        ):
            return {**existing_meta, "cached": True}

    snippets, language_code = _fetch_transcript(video_id, langs)
    chunks = _build_timestamped_chunks(
        snippets,
        video_id=video_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    try:
        embeddings = OllamaEmbeddings(model=embed_model)
        vector_store = FAISS.from_documents(chunks, embeddings)
    except Exception as exc:
        raise RagServiceError(
            f"Failed to generate embeddings with Ollama model '{embed_model}'. "
            f"Make sure Ollama is running and the model is pulled. Details: {exc}",
            status_code=503,
        ) from exc

    vdir.mkdir(parents=True, exist_ok=True)
    index_dir = vdir / "faiss_index"
    if index_dir.exists():
        shutil.rmtree(index_dir)
    vector_store.save_local(str(index_dir))

    chunks_payload = [
        {
            "chunk_index": doc.metadata["chunk_index"],
            "start": doc.metadata["start"],
            "end": doc.metadata["end"],
            "content": doc.page_content,
        }
        for doc in chunks
    ]
    (vdir / "chunks.json").write_text(
        json.dumps(chunks_payload, ensure_ascii=False), encoding="utf-8"
    )

    duration_seconds = max((doc.metadata["end"] for doc in chunks), default=0.0)
    preview = chunks[0].page_content[:220].strip()
    meta = {
        "video_id": video_id,
        "youtube_url": f"https://www.youtube.com/watch?v={video_id}",
        "thumbnail_url": f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
        "language": language_code,
        "embed_model": embed_model,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunk_count": len(chunks),
        "duration_seconds": round(duration_seconds, 1),
        "duration_label": format_timestamp(duration_seconds),
        "preview_text": preview,
        "indexed_at": datetime.now(timezone.utc).isoformat(),
    }
    (vdir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with _cache_lock:
        _loaded_stores[video_id] = _LoadedStore(
            embed_model=embed_model, vector_store=vector_store
        )

    return {**meta, "cached": False}


def delete_video(video_id: str) -> bool:
    clean_id = extract_video_id(video_id)
    vdir = _video_dir(clean_id)
    with _cache_lock:
        _loaded_stores.pop(clean_id, None)
    if not vdir.exists():
        return False
    shutil.rmtree(vdir)
    return True


def _get_vector_store(video_id: str) -> tuple[FAISS, dict[str, Any]]:
    meta = read_video_meta(video_id)
    index_dir = _video_dir(video_id) / "faiss_index"
    if not meta or not index_dir.is_dir():
        raise RagServiceError(
            f"Video '{video_id}' is not indexed yet. Load it first.", status_code=404
        )

    embed_model = meta.get("embed_model", DEFAULT_EMBED_MODEL)
    with _cache_lock:
        loaded = _loaded_stores.get(video_id)
        if loaded and loaded.embed_model == embed_model:
            return loaded.vector_store, meta

    try:
        embeddings = OllamaEmbeddings(model=embed_model)
        vector_store = FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
    except Exception as exc:
        raise RagServiceError(
            f"Failed to load cached FAISS index for '{video_id}': {exc}",
            status_code=500,
        ) from exc

    with _cache_lock:
        _loaded_stores[video_id] = _LoadedStore(
            embed_model=embed_model, vector_store=vector_store
        )

    return vector_store, meta


def _split_thinking(response: Any) -> tuple[str, str | None]:
    raw_content = response.content if isinstance(response.content, str) else str(response.content)
    thinking = None

    additional = getattr(response, "additional_kwargs", None) or {}
    if isinstance(additional.get("reasoning_content"), str) and additional["reasoning_content"].strip():
        thinking = additional["reasoning_content"].strip()

    match = _THINK_BLOCK_RE.search(raw_content)
    if match:
        if not thinking:
            thinking = match.group(1).strip()
        raw_content = _THINK_BLOCK_RE.sub("", raw_content).strip()

    return raw_content.strip(), thinking


def _build_sources(docs: list[Document], video_id: str) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    for idx, doc in enumerate(docs, start=1):
        start = float(doc.metadata.get("start", 0.0))
        end = float(doc.metadata.get("end", start))
        sources.append(
            {
                "index": idx,
                "chunk_index": int(doc.metadata.get("chunk_index", idx - 1)),
                "start": start,
                "end": end,
                "timestamp_label": f"{format_timestamp(start)} – {format_timestamp(end)}",
                "url": f"https://www.youtube.com/watch?v={video_id}&t={int(start)}s",
                "content": doc.page_content,
            }
        )
    return sources


def ask_question(
    video_id: str,
    question: str,
    *,
    llm_model: str = DEFAULT_LLM_MODEL,
    search_type: str = "mmr",
    top_k: int = DEFAULT_TOP_K,
    temperature: float = 0.2,
    reasoning: bool = False,
) -> dict[str, Any]:
    clean_id = extract_video_id(video_id)
    clean_question = question.strip()
    if not clean_question:
        raise RagServiceError("Please enter a question.", status_code=400)

    vector_store, _ = _get_vector_store(clean_id)

    search_kwargs: dict[str, Any] = {"k": top_k}
    if search_type == "mmr":
        search_kwargs["fetch_k"] = max(top_k * 3, 12)
    else:
        search_type = "similarity"

    retriever = vector_store.as_retriever(
        search_type=search_type,
        search_kwargs=search_kwargs,
    )

    try:
        docs = retriever.invoke(clean_question)
    except Exception as exc:
        raise RagServiceError(
            f"Retrieval failed. Make sure Ollama is running. Details: {exc}",
            status_code=503,
        ) from exc

    context_blocks = [
        f"[Excerpt {i} | {format_timestamp(float(d.metadata.get('start', 0.0)))}]\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    ]
    context_text = "\n\n".join(context_blocks)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant answering questions about a YouTube video transcript.\n"
                "Answer ONLY using the provided transcript excerpts.\n"
                "When helpful, cite excerpt timestamps like [Excerpt 1].\n"
                "If the provided excerpts do not contain enough information, clearly say you don't know based on the retrieved excerpts.",
            ),
            (
                "human",
                "Transcript excerpts:\n{context}\n\nQuestion: {question}",
            ),
        ]
    )

    try:
        llm = ChatOllama(
            model=llm_model,
            temperature=temperature,
            reasoning=reasoning,
        )
        chain = prompt | llm
        response = chain.invoke({"context": context_text, "question": clean_question})
    except Exception as exc:
        raise RagServiceError(
            f"LLM generation failed with Ollama model '{llm_model}'. "
            f"Check that Ollama is running and the model is pulled. Details: {exc}",
            status_code=503,
        ) from exc

    answer, thinking = _split_thinking(response)
    return {
        "video_id": clean_id,
        "question": clean_question,
        "answer": answer,
        "thinking": thinking,
        "sources": _build_sources(docs, clean_id),
        "model": llm_model,
        "search_type": search_type,
        "top_k": top_k,
    }


def summarize_video(
    video_id: str,
    *,
    llm_model: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.2,
    reasoning: bool = False,
) -> dict[str, Any]:
    """Summarize the full cached transcript via map-reduce over batched chunks."""
    clean_id = extract_video_id(video_id)
    chunks_path = _video_dir(clean_id) / "chunks.json"
    if not chunks_path.is_file():
        raise RagServiceError(
            f"Video '{clean_id}' is not indexed yet. Load it first.", status_code=404
        )

    raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not raw_chunks:
        raise RagServiceError("No transcript chunks found for this video.", status_code=422)

    # Group adjacent chunks into batches (~5500 chars) capped at 10 sections
    # so summarizing a long podcast stays responsive on local models.
    target_chars = 5500
    batches: list[dict[str, Any]] = []
    cur_parts: list[str] = []
    cur_len = 0
    cur_start = float(raw_chunks[0]["start"])
    cur_end = float(raw_chunks[0]["end"])

    for ch in raw_chunks:
        text = str(ch["content"])
        if cur_parts and cur_len + len(text) > target_chars:
            batches.append({"start": cur_start, "end": cur_end, "text": " ".join(cur_parts)})
            cur_parts = []
            cur_len = 0
            cur_start = float(ch["start"])
        cur_parts.append(text)
        cur_len += len(text)
        cur_end = float(ch["end"])
    if cur_parts:
        batches.append({"start": cur_start, "end": cur_end, "text": " ".join(cur_parts)})

    max_batches = 10
    sampled = False
    if len(batches) > max_batches:
        step = len(batches) / max_batches
        batches = [batches[int(i * step)] for i in range(max_batches)]
        sampled = True

    try:
        llm = ChatOllama(
            model=llm_model,
            temperature=temperature,
            reasoning=reasoning,
        )

        if len(batches) == 1:
            single_prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Summarize this YouTube video transcript accurately using only the provided text. "
                        "Provide a brief overview paragraph followed by 4-6 key bullet points.",
                    ),
                    ("human", "{text}"),
                ]
            )
            resp = (single_prompt | llm).invoke({"text": batches[0]["text"]})
            summary, thinking = _split_thinking(resp)
            return {
                "video_id": clean_id,
                "summary": summary,
                "thinking": thinking,
                "sections_covered": 1,
                "sampled": False,
                "model": llm_model,
            }

        map_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Write 2-3 concise bullet points capturing the main topics and facts in this transcript segment. "
                    "Use only the provided text.",
                ),
                ("human", "Segment ({time_range}):\n{text}"),
            ]
        )
        map_chain = map_prompt | llm

        section_notes: list[str] = []
        for batch in batches:
            time_range = f"{format_timestamp(batch['start'])} – {format_timestamp(batch['end'])}"
            resp = map_chain.invoke({"time_range": time_range, "text": batch["text"]})
            note_text, _ = _split_thinking(resp)
            section_notes.append(f"[{time_range}]\n{note_text}")

        reduce_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Combine these chronological transcript section notes into a cohesive summary of the video. "
                    "Start with a 2-3 sentence overview, then list the main themes as concise bullet points.",
                ),
                ("human", "{notes}"),
            ]
        )
        final_resp = (reduce_prompt | llm).invoke({"notes": "\n\n".join(section_notes)})
        summary, thinking = _split_thinking(final_resp)
    except Exception as exc:
        raise RagServiceError(
            f"Summarization failed with Ollama model '{llm_model}'. Details: {exc}",
            status_code=503,
        ) from exc

    return {
        "video_id": clean_id,
        "summary": summary,
        "thinking": thinking,
        "sections_covered": len(batches),
        "sampled": sampled,
        "model": llm_model,
    }


def list_ollama_models() -> tuple[bool, list[str]]:
    """Return (ollama_online, model_names)."""
    req = urllib.request.Request(OLLAMA_TAGS_URL, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", []) if m.get("name")]
        return True, models
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return False, []
