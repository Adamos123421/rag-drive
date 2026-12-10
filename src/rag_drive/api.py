"""HTTP API. Also runs the Drive sync and the cleanup of old uploads in a background thread.

    uvicorn rag_drive.api:app --port 8000

Private spaces: every visitor has a random space ID (kept in their page URL). Uploads
are stored under that ID, and questions only search that space's uploads plus the
shared Drive documents. Anyone holding the ID can use the space, like a private link.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime

import anthropic
import openai
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from .config import get_settings
from .embeddings import get_embedder
from .ingest import Ingestor, UploadRejected, ingest_upload
from .rag import RagEngine
from .sources import make_source
from .store import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger(__name__)

# Space IDs are random URL-safe tokens (the UI makes 22-character ones).
SPACE_PATTERN = r"^[A-Za-z0-9_-]{16,64}$"


class State:
    store: Store
    engine: RagEngine
    embedder = None
    ingestor: Ingestor | None = None
    source_error: str | None = None
    last_sync: dict | None = None


state = State()


# --- background work ----------------------------------------------------------------


def _background_loop(interval: int, stop: threading.Event) -> None:
    while not stop.is_set():
        if state.ingestor:
            _run_sync()
        _cleanup_uploads()
        stop.wait(interval)


def _run_sync() -> dict:
    try:
        report = state.ingestor.sync()
        state.last_sync = {"at": datetime.now().isoformat(timespec="seconds"), **asdict(report)}
    except Exception as exc:
        log.exception("Sync failed")
        state.last_sync = {"at": datetime.now().isoformat(timespec="seconds"), "error": str(exc)}
    return state.last_sync


def _cleanup_uploads() -> None:
    try:
        deleted = state.store.delete_expired_uploads(get_settings().upload_ttl_hours)
        if deleted:
            log.info("Deleted %d expired uploads", deleted)
    except Exception:
        log.exception("Upload cleanup failed")


class RateLimiter:
    """Sliding one-hour windows, in memory (enough for a single API instance)."""

    def __init__(self, what: str, window: float = 3600.0):
        self.what = what
        self.window = window
        self._events: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, space: str, per_space: int, total: int) -> None:
        """Count one event for the space and for the whole app, or raise 429 if either is full."""
        now = time.monotonic()
        limits = [(space, per_space, "this space"), ("*", total, "the whole demo")]
        with self._lock:
            for key, limit, scope in limits:
                events = self._events[key]
                while events and now - events[0] >= self.window:
                    events.popleft()
                if len(events) >= limit:
                    wait = int(self.window - (now - events[0])) // 60 + 1
                    raise HTTPException(
                        429, f"{self.what} limit reached for {scope}. Try again in {wait} min."
                    )
            for key, _, _ in limits:
                self._events[key].append(now)


questions = RateLimiter("Question")
uploads = RateLimiter("Upload")


def _count_question(workspace: str | None) -> None:
    settings = get_settings()
    questions.hit(
        workspace or "shared", settings.questions_per_hour, settings.total_questions_per_hour
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    state.embedder = get_embedder(settings)
    state.store = Store(settings.database_url, state.embedder.dim, settings.fts_language)
    state.engine = RagEngine(settings, state.store, state.embedder)
    try:
        state.ingestor = Ingestor(settings, state.store, state.embedder, make_source(settings))
    except Exception as exc:
        # Keep serving uploads and questions; /health shows the problem.
        state.source_error = str(exc)
        log.error("PDF source unavailable, sync disabled: %s", exc)

    stop = threading.Event()
    thread = None
    if settings.sync_interval_seconds > 0:
        thread = threading.Thread(
            target=_background_loop, args=(settings.sync_interval_seconds, stop), daemon=True
        )
        thread.start()
    yield
    stop.set()
    if thread:
        thread.join(timeout=10)
    state.store.close()


app = FastAPI(title="rag-drive", version="0.2.0", lifespan=lifespan)


# --- schemas -------------------------------------------------------------------


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    workspace: str | None = Field(
        default=None,
        pattern=SPACE_PATTERN,
        description="The visitor's private space. Without it, only shared documents are searched.",
    )
    document_ids: list[int] | None = Field(
        default=None, description="Restrict the search to these documents (IDs from GET /documents)."
    )
    top_k: int | None = Field(default=None, ge=1, le=30)


class SourceOut(BaseModel):
    number: int
    document_name: str
    pages: str
    link: str | None
    quotes: list[str]
    excerpt: str


class ChunkOut(BaseModel):
    document_id: int
    document_name: str
    pages: str
    score: float
    content: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    retrieved: list[ChunkOut]
    model: str | None
    stop_reason: str | None
    input_tokens: int
    output_tokens: int


def _chunk_out(hit) -> ChunkOut:
    return ChunkOut(
        document_id=hit.document_id,
        document_name=hit.document_name,
        pages=hit.pages,
        score=round(hit.score, 5),
        content=hit.content,
    )


def _call_provider(fn, *args):
    """Run an embedding or LLM call and turn provider errors into clear HTTP errors."""
    try:
        return fn(*args)
    except ValueError as exc:  # configuration problem, e.g. missing VERTEX_PROJECT_ID
        raise HTTPException(500, str(exc)) from exc
    except (openai.AuthenticationError, anthropic.AuthenticationError) as exc:
        raise HTTPException(
            502, "The provider rejected the API key: check OPENAI_API_KEY / ANTHROPIC_API_KEY."
        ) from exc
    except (openai.RateLimitError, anthropic.RateLimitError) as exc:
        raise HTTPException(503, "Provider rate limit or quota reached, try again later.") from exc
    except (openai.APIStatusError, anthropic.APIStatusError) as exc:
        raise HTTPException(502, f"Provider API error {exc.status_code}: {exc.message}") from exc
    except (openai.APIConnectionError, anthropic.APIConnectionError) as exc:
        raise HTTPException(503, "Could not reach the provider API.") from exc
    except (openai.OpenAIError, anthropic.AnthropicError) as exc:  # e.g. no API key set at all
        raise HTTPException(500, f"Provider client error: {exc}") from exc


# --- routes --------------------------------------------------------------------


@app.get("/health")
def health() -> dict:
    settings = get_settings()
    total, ready = state.store.count_documents()
    return {
        "status": "ok",
        "source": settings.source,
        "source_error": state.source_error,
        "documents": total,
        "ready": ready,
        "last_sync": state.last_sync,
        "embedding_backend": settings.embedding_backend,
        "llm_backend": settings.llm_backend,
        "model": settings.answer_model,
        "limits": {
            "max_upload_mb": settings.max_upload_mb,
            "max_upload_pages": settings.max_upload_pages,
            "max_documents_per_space": settings.max_documents_per_space,
            "upload_ttl_hours": settings.upload_ttl_hours,
            "questions_per_hour": settings.questions_per_hour,
            "uploads_per_hour": settings.uploads_per_hour,
        },
    }


@app.get("/documents")
def documents(workspace: str | None = Query(default=None, pattern=SPACE_PATTERN)) -> list[dict]:
    """The space's own uploads (`mine: true`) and the shared Drive documents."""
    return state.store.list_documents(
        workspace, include_shared=get_settings().share_drive_documents
    )


@app.post("/upload")
def upload(
    workspace: str = Form(pattern=SPACE_PATTERN),
    file: UploadFile = File(...),
) -> dict:
    """Index a PDF into the visitor's private space."""
    settings = get_settings()
    _cleanup_uploads()  # also runs when the background loop is off
    if state.store.count_workspace_documents(workspace) >= settings.max_documents_per_space:
        raise HTTPException(
            409,
            f"This space already holds {settings.max_documents_per_space} documents: "
            "delete one before adding another.",
        )
    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File too large: the limit is {settings.max_upload_mb} MB.")
    uploads.hit(workspace, settings.uploads_per_hour, settings.total_uploads_per_hour)
    try:
        return _call_provider(
            ingest_upload, settings, state.store, state.embedder, file.filename, data, workspace
        )
    except UploadRejected as exc:
        raise HTTPException(422, str(exc)) from exc


@app.delete("/documents/{document_id}")
def delete_document(
    document_id: int, workspace: str = Query(pattern=SPACE_PATTERN)
) -> dict:
    if not state.store.delete_workspace_document(document_id, workspace):
        raise HTTPException(404, "No such document in this space.")
    return {"deleted": document_id}


@app.post("/sync")
def sync_now() -> dict:
    if state.ingestor is None:
        raise HTTPException(503, f"PDF source not configured: {state.source_error}")
    return _run_sync()


@app.post("/retrieve", response_model=list[ChunkOut])
def retrieve(request: AskRequest) -> list[ChunkOut]:
    """Search only, no LLM call: shows what the model would be given."""
    _count_question(request.workspace)
    hits = _call_provider(
        state.engine.retrieve,
        request.question, request.document_ids, request.top_k, request.workspace,
    )
    return [_chunk_out(h) for h in hits]


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    _count_question(request.workspace)
    answer = _call_provider(
        state.engine.answer,
        request.question, request.document_ids, request.top_k, request.workspace,
    )
    return AskResponse(
        answer=answer.text,
        sources=[SourceOut(**asdict(s)) for s in answer.sources],
        retrieved=[_chunk_out(h) for h in answer.retrieved],
        model=answer.model,
        stop_reason=answer.stop_reason,
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
    )
