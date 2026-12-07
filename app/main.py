"""FastAPI application: routes, dependency wiring and error handling.

Run with ``uvicorn app.main:app --reload``. Tests build isolated apps with
:func:`create_app`, injecting fake LLM / embedding models.
"""

import json
import logging
import shutil
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Request, Response, UploadFile, status
from fastapi import Path as PathParam
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import Settings, configure_logging, get_settings
from app.exceptions import AppError, ServiceNotReadyError
from app.graph.workflow import ResearchAgent, build_graph
from app.ingestion import load_and_split, sanitize_filename, save_upload
from app.providers import build_chat_model, build_embeddings
from app.schemas import (
    SESSION_ID_PATTERN,
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    Source,
    UploadFailure,
    UploadResponse,
)
from app.vectorstore import DocumentRecord, VectorStoreManager

logger = logging.getLogger(__name__)

UI_FILE = Path(__file__).parent / "static" / "index.html"


@dataclass
class Services:
    """Long-lived dependencies created at startup."""

    settings: Settings
    store: VectorStoreManager | None = None
    agent: ResearchAgent | None = None
    init_error: str | None = None


def _to_document_info(record: DocumentRecord) -> DocumentInfo:
    return DocumentInfo(
        name=record.name,
        chunks=record.chunks,
        pages=record.pages,
        size_bytes=record.size_bytes,
        uploaded_at=record.uploaded_at,
    )


def _sse(event: str, data: dict[str, Any]) -> str:
    """Format one Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(
    settings: Settings | None = None,
    llm: BaseChatModel | None = None,
    embeddings: Embeddings | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        settings: Configuration; defaults to :func:`get_settings`.
        llm: Chat model override (tests); defaults to the configured provider.
        embeddings: Embedding model override (tests); defaults to the configured provider.
    """
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level)
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        services = Services(settings=settings)
        try:
            embedding_model = embeddings or build_embeddings(settings)
            chat_model = llm or build_chat_model(settings)
            store = VectorStoreManager(embedding_model, settings.index_dir)
            store.load()
            services.store = store
            services.agent = ResearchAgent(build_graph(chat_model, store, settings))
            logger.info("%s ready", settings.app_name)
        except Exception as exc:
            # Start anyway so /health can explain what is wrong (e.g. missing API key).
            logger.exception("Startup failed; serving in degraded mode")
            services.init_error = f"{type(exc).__name__}: {exc}"
        app.state.services = services
        yield
        logger.info("Shutting down")

    app = FastAPI(
        title=settings.app_name,
        description="Upload documents and ask questions about them. "
        "A LangGraph agent retrieves, grades and cites relevant passages.",
        version="1.0.0",
        lifespan=lifespan,
        responses={
            502: {"model": ErrorResponse, "description": "LLM / embedding provider error"},
            503: {"model": ErrorResponse, "description": "Service not ready"},
        },
    )

    # ------------------------------------------------------------ error handling
    @app.exception_handler(AppError)
    async def _app_error_handler(_: Request, exc: AppError) -> JSONResponse:
        log = logger.error if exc.status_code >= 500 else logger.info
        log("%s (%d): %s", exc.error_code, exc.status_code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(error=exc.error_code, detail=exc.message).model_dump(),
        )

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error: %s", exc)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="internal_error", detail="Internal server error."
            ).model_dump(),
        )

    # -------------------------------------------------------------- dependencies
    def get_services(request: Request) -> Services:
        return request.app.state.services

    def get_store(services: Annotated[Services, Depends(get_services)]) -> VectorStoreManager:
        if services.store is None:
            raise ServiceNotReadyError(f"Service not ready: {services.init_error}")
        return services.store

    def get_agent(services: Annotated[Services, Depends(get_services)]) -> ResearchAgent:
        if services.agent is None:
            raise ServiceNotReadyError(f"Service not ready: {services.init_error}")
        return services.agent

    ServicesDep = Annotated[Services, Depends(get_services)]
    StoreDep = Annotated[VectorStoreManager, Depends(get_store)]
    AgentDep = Annotated[ResearchAgent, Depends(get_agent)]

    # -------------------------------------------------------------------- routes
    @app.get("/", include_in_schema=False)
    async def ui() -> FileResponse:
        """Serve the single-page chat UI."""
        return FileResponse(UI_FILE, media_type="text/html")

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(services: ServicesDep, response: Response) -> HealthResponse:
        """Report readiness, index size and the configured model."""
        ready = services.agent is not None and services.store is not None
        if not ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        store = services.store
        return HealthResponse(
            status="ok" if ready else "degraded",
            documents=len(store.list_documents()) if store else 0,
            chunks=store.chunk_count if store else 0,
            llm_provider=settings.llm_provider,
            llm_model=settings.llm_model,
            detail=services.init_error,
        )

    @app.post(
        "/upload",
        response_model=UploadResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
        responses={
            413: {"model": ErrorResponse},
            415: {"model": ErrorResponse},
            422: {"model": ErrorResponse},
        },
    )
    async def upload(
        store: StoreDep,
        files: Annotated[list[UploadFile], File(description="PDF, TXT or MD files")],
    ) -> UploadResponse:
        """Ingest one or more files: load, split, embed and index them.

        Re-uploading a file with the same name replaces the previous version.
        If every file fails, the first error is returned with its status code;
        otherwise failures are reported per file alongside the successes.
        """
        # Reject unsupported types before doing any work.
        names = [sanitize_filename(f.filename) for f in files]

        uploaded: list[DocumentInfo] = []
        failed: list[UploadFailure] = []
        first_error: AppError | None = None

        for upload_file, name in zip(files, names, strict=True):
            # Stage the file so a failed re-upload never clobbers the original.
            staging_dir = settings.uploads_dir / ".staging" / uuid.uuid4().hex
            staged = staging_dir / name
            try:
                size = await run_in_threadpool(
                    save_upload, upload_file.file, staged, settings.max_upload_bytes
                )
                chunks = await load_and_split(staged, settings.chunk_size, settings.chunk_overlap)
                record = await store.add_document(name, chunks, size_bytes=size)
                await run_in_threadpool(staged.replace, settings.uploads_dir / name)
                uploaded.append(_to_document_info(record))
            except AppError as exc:
                logger.warning("Upload of %s failed: %s", name, exc.message)
                failed.append(UploadFailure(filename=name, error=exc.message))
                first_error = first_error or exc
            finally:
                await upload_file.close()
                shutil.rmtree(staging_dir, ignore_errors=True)

        if not uploaded and first_error is not None:
            raise first_error
        return UploadResponse(uploaded=uploaded, failed=failed)

    @app.get("/documents", response_model=DocumentListResponse, tags=["documents"])
    async def list_documents(store: StoreDep) -> DocumentListResponse:
        """List every ingested document."""
        return DocumentListResponse(
            documents=[_to_document_info(r) for r in store.list_documents()],
            total_chunks=store.chunk_count,
        )

    @app.delete(
        "/documents/{name}",
        response_model=DeleteResponse,
        tags=["documents"],
        responses={404: {"model": ErrorResponse}},
    )
    async def delete_document(name: str, store: StoreDep) -> DeleteResponse:
        """Remove a document's chunks from the index and delete the stored file."""
        removed = await store.delete_document(name)
        stored_file = settings.uploads_dir / name
        if stored_file.resolve().parent == settings.uploads_dir.resolve():
            stored_file.unlink(missing_ok=True)
        return DeleteResponse(deleted=name, chunks_removed=removed)

    @app.post("/query", response_model=QueryResponse, tags=["query"])
    async def query(request: QueryRequest, agent: AgentDep) -> QueryResponse:
        """Answer a question about the uploaded documents, with citations."""
        logger.info("Query [session=%s]: %s", request.session_id, request.question)
        result = await agent.ask(request.question, request.session_id)
        return QueryResponse(
            answer=result.answer,
            sources=[Source(**s) for s in result.sources],
            session_id=request.session_id,
            query_type=result.query_type,
        )

    @app.post(
        "/query/stream",
        tags=["query"],
        response_class=StreamingResponse,
        responses={200: {"content": {"text/event-stream": {}}}},
    )
    async def query_stream(request: QueryRequest, agent: AgentDep) -> StreamingResponse:
        """Stream the answer as Server-Sent Events.

        Events: ``token`` (``{"content"}``) for each answer fragment, then
        ``sources`` (``{"sources": [...]}``) and ``done``
        (``{"session_id", "query_type"}``). Failures emit a single ``error``
        event (``{"error", "detail"}``) because the HTTP status is already sent.
        """
        logger.info("Stream query [session=%s]: %s", request.session_id, request.question)

        async def event_source() -> AsyncIterator[str]:
            try:
                async for event in agent.astream(request.question, request.session_id):
                    if event["event"] == "token":
                        yield _sse("token", event["data"])
                    elif event["event"] == "result":
                        result = event["data"]
                        yield _sse("sources", {"sources": result["sources"]})
                        yield _sse(
                            "done",
                            {"session_id": request.session_id, "query_type": result["query_type"]},
                        )
            except AppError as exc:
                logger.error("Stream failed: %s", exc.message)
                yield _sse("error", {"error": exc.error_code, "detail": exc.message})
            except Exception:
                logger.exception("Stream failed unexpectedly")
                yield _sse("error", {"error": "internal_error", "detail": "Internal server error."})

        return StreamingResponse(
            event_source(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.delete(
        "/sessions/{session_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["query"],
    )
    async def reset_session(
        session_id: Annotated[str, PathParam(max_length=128, pattern=SESSION_ID_PATTERN)],
        agent: AgentDep,
    ) -> Response:
        """Forget the conversation history of a session."""
        await agent.reset_session(session_id)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    return app


app = create_app()
