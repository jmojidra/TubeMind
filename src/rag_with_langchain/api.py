from __future__ import annotations

from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_with_langchain.rag_service import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBED_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_TOP_K,
    RagServiceError,
    ask_question,
    delete_video,
    index_video,
    list_indexed_videos,
    list_ollama_models,
    summarize_video,
)

app = FastAPI(
    title="YouTube RAG API",
    description="FastAPI backend for chatting with YouTube video transcripts via LangChain, FAISS, and Ollama.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IndexVideoRequest(BaseModel):
    url_or_id: str = Field(..., min_length=1, description="YouTube URL or 11-character video ID")
    embed_model: str = Field(default=DEFAULT_EMBED_MODEL)
    languages: list[str] = Field(default_factory=lambda: ["en"])
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, ge=200, le=4000)
    chunk_overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP, ge=0, le=1000)
    force_reindex: bool = Field(default=False)


class ChatRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    llm_model: str = Field(default=DEFAULT_LLM_MODEL)
    search_type: Literal["mmr", "similarity"] = Field(default="mmr")
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=12)
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    reasoning: bool = Field(default=False)


class SummarizeRequest(BaseModel):
    video_id: str = Field(..., min_length=1)
    llm_model: str = Field(default=DEFAULT_LLM_MODEL)
    temperature: float = Field(default=0.2, ge=0.0, le=1.5)
    reasoning: bool = Field(default=False)


@app.get("/api/health")
def health() -> dict:
    ollama_online, models = list_ollama_models()
    embed_models = [m for m in models if "embed" in m.lower()] or [DEFAULT_EMBED_MODEL]
    llm_models = [m for m in models if "embed" not in m.lower()] or [DEFAULT_LLM_MODEL]
    return {
        "status": "ok",
        "ollama_online": ollama_online,
        "models": models,
        "embed_models": embed_models,
        "llm_models": llm_models,
        "defaults": {
            "embed_model": DEFAULT_EMBED_MODEL,
            "llm_model": DEFAULT_LLM_MODEL,
            "chunk_size": DEFAULT_CHUNK_SIZE,
            "chunk_overlap": DEFAULT_CHUNK_OVERLAP,
            "top_k": DEFAULT_TOP_K,
            "search_type": "mmr",
        },
    }


@app.get("/api/videos")
def get_videos() -> dict:
    return {"videos": list_indexed_videos()}


@app.post("/api/videos/index")
def post_index_video(payload: IndexVideoRequest) -> dict:
    if payload.chunk_overlap >= payload.chunk_size:
        raise HTTPException(
            status_code=400,
            detail="chunk_overlap must be smaller than chunk_size.",
        )
    try:
        return index_video(
            payload.url_or_id,
            embed_model=payload.embed_model,
            languages=payload.languages,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
            force_reindex=payload.force_reindex,
        )
    except RagServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.delete("/api/videos/{video_id}")
def remove_video(video_id: str) -> dict:
    try:
        deleted = delete_video(video_id)
    except RagServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")
    return {"deleted": True, "video_id": video_id}


@app.post("/api/chat")
def post_chat(payload: ChatRequest) -> dict:
    try:
        return ask_question(
            payload.video_id,
            payload.question,
            llm_model=payload.llm_model,
            search_type=payload.search_type,
            top_k=payload.top_k,
            temperature=payload.temperature,
            reasoning=payload.reasoning,
        )
    except RagServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


@app.post("/api/summarize")
def post_summarize(payload: SummarizeRequest) -> dict:
    try:
        return summarize_video(
            payload.video_id,
            llm_model=payload.llm_model,
            temperature=payload.temperature,
            reasoning=payload.reasoning,
        )
    except RagServiceError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc
