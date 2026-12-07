"""FAISS vector store management: load, save, add, delete and search.

The FAISS index is persisted under ``<data_dir>/faiss_index`` together with a
small JSON manifest (``documents.json``) that records which chunk IDs belong to
which source document. The manifest makes listing and deleting documents cheap
and independent of FAISS internals.

``langchain-community`` is in maintenance mode; it is only imported here, so
swapping the FAISS wrapper later touches just this module.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
import warnings
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.exceptions import DocumentNotFoundError, LLMError

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)

INDEX_NAME = "index"
MANIFEST_FILE = "documents.json"


@dataclass
class DocumentRecord:
    """Manifest entry describing one ingested source document."""

    name: str
    chunk_ids: list[str]
    pages: int | None = None
    size_bytes: int = 0
    uploaded_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def chunks(self) -> int:
        """Number of chunks stored for this document."""
        return len(self.chunk_ids)


class VectorStoreManager:
    """Owns the FAISS index and its manifest; safe for concurrent async use.

    Mutations and searches are serialised with an :class:`asyncio.Lock`, and the
    blocking FAISS / disk work runs in a worker thread so the event loop stays
    responsive. Embedding calls happen outside the lock.
    """

    def __init__(self, embeddings: Embeddings, index_dir: Path) -> None:
        self._embeddings = embeddings
        self._index_dir = index_dir
        self._store: FAISS | None = None
        self._manifest: dict[str, DocumentRecord] = {}
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ state
    @property
    def is_empty(self) -> bool:
        """True when no chunks are indexed."""
        return self._store is None or self._store.index.ntotal == 0

    @property
    def chunk_count(self) -> int:
        """Total number of indexed chunks."""
        return 0 if self._store is None else int(self._store.index.ntotal)

    def list_documents(self) -> list[DocumentRecord]:
        """Return manifest entries sorted by document name."""
        return sorted(self._manifest.values(), key=lambda r: r.name.lower())

    def document_names(self) -> list[str]:
        """Return the names of all ingested documents."""
        return [r.name for r in self.list_documents()]

    # ------------------------------------------------------------ persistence
    def load(self) -> None:
        """Load the index and manifest from disk, if present.

        A corrupt or inconsistent index is logged and the store starts empty
        rather than crashing the service.
        """
        index_file = self._index_dir / f"{INDEX_NAME}.faiss"
        if not index_file.exists():
            logger.info("No FAISS index at %s; starting empty", self._index_dir)
            return
        try:
            self._store = FAISS.load_local(
                str(self._index_dir),
                self._embeddings,
                index_name=INDEX_NAME,
                # The pickle is written by this service only; never point
                # DATA_DIR at an index from an untrusted source.
                allow_dangerous_deserialization=True,
            )
        except Exception:
            logger.exception("Failed to load FAISS index from %s; starting empty", self._index_dir)
            self._store = None
            return

        self._manifest = self._read_manifest() or self._rebuild_manifest()
        logger.info(
            "Loaded FAISS index: %d chunk(s) across %d document(s)",
            self.chunk_count,
            len(self._manifest),
        )

    def _read_manifest(self) -> dict[str, DocumentRecord]:
        path = self._index_dir / MANIFEST_FILE
        if not path.exists():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return {name: DocumentRecord(**rec) for name, rec in raw.items()}
        except (json.JSONDecodeError, TypeError) as exc:
            logger.warning("Manifest unreadable (%s); rebuilding from the index", exc)
            return {}

    def _rebuild_manifest(self) -> dict[str, DocumentRecord]:
        """Reconstruct the manifest from document metadata stored in FAISS."""
        assert self._store is not None
        manifest: dict[str, DocumentRecord] = {}
        for doc_id in self._store.index_to_docstore_id.values():
            doc = self._store.docstore.search(doc_id)
            if not isinstance(doc, Document):
                continue
            name = doc.metadata.get("source", "unknown")
            record = manifest.setdefault(name, DocumentRecord(name=name, chunk_ids=[]))
            record.chunk_ids.append(doc_id)
            page = doc.metadata.get("page")
            if isinstance(page, int):
                record.pages = max(record.pages or 0, page)
        if manifest:
            logger.info("Rebuilt manifest for %d document(s)", len(manifest))
        return manifest

    def _persist(self) -> None:
        """Write the index and manifest to disk (call from a worker thread)."""
        self._index_dir.mkdir(parents=True, exist_ok=True)
        if self.is_empty:
            for name in (f"{INDEX_NAME}.faiss", f"{INDEX_NAME}.pkl", MANIFEST_FILE):
                (self._index_dir / name).unlink(missing_ok=True)
            self._store = None
            logger.info("Index is empty; removed persisted files")
            return

        assert self._store is not None
        self._store.save_local(str(self._index_dir), index_name=INDEX_NAME)
        manifest_path = self._index_dir / MANIFEST_FILE
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({n: asdict(r) for n, r in self._manifest.items()}, indent=2),
            encoding="utf-8",
        )
        tmp.replace(manifest_path)
        logger.debug("Persisted index (%d chunks) to %s", self.chunk_count, self._index_dir)

    # -------------------------------------------------------------- mutations
    async def add_document(
        self, name: str, chunks: list[Document], size_bytes: int = 0
    ) -> DocumentRecord:
        """Embed and index the chunks of one document, replacing any old version.

        Raises:
            LLMError: If the embedding provider fails.
        """
        texts = [c.page_content for c in chunks]
        try:
            vectors = await self._embeddings.aembed_documents(texts)
        except Exception as exc:
            logger.exception("Embedding failed for %s", name)
            raise LLMError(f"Embedding provider failed: {exc}") from exc

        pages = [c.metadata["page"] for c in chunks if isinstance(c.metadata.get("page"), int)]
        record = DocumentRecord(
            name=name,
            chunk_ids=[str(uuid.uuid4()) for _ in chunks],
            pages=max(pages) if pages else None,
            size_bytes=size_bytes,
        )

        def _write() -> None:
            if name in self._manifest:
                logger.info("Replacing existing document %s", name)
                self._delete_ids(self._manifest.pop(name).chunk_ids)
            pairs = list(zip(texts, vectors, strict=True))
            metadatas = [dict(c.metadata) for c in chunks]
            if self._store is None:
                self._store = FAISS.from_embeddings(
                    pairs, self._embeddings, metadatas=metadatas, ids=record.chunk_ids
                )
            else:
                self._store.add_embeddings(pairs, metadatas=metadatas, ids=record.chunk_ids)
            self._manifest[name] = record
            self._persist()

        async with self._lock:
            await asyncio.to_thread(_write)
        logger.info("Indexed %s: %d chunk(s)", name, record.chunks)
        return record

    async def delete_document(self, name: str) -> int:
        """Remove a document's chunks from the index.

        Returns:
            The number of chunks removed.

        Raises:
            DocumentNotFoundError: If the document is not indexed.
        """

        def _delete() -> int:
            record = self._manifest.pop(name, None)
            if record is None:
                raise DocumentNotFoundError(f"Document '{name}' is not in the index.")
            self._delete_ids(record.chunk_ids)
            self._persist()
            return record.chunks

        async with self._lock:
            removed = await asyncio.to_thread(_delete)
        logger.info("Deleted %s (%d chunk(s))", name, removed)
        return removed

    def _delete_ids(self, ids: list[str]) -> None:
        if self._store is None or not ids:
            return
        present = set(self._store.index_to_docstore_id.values())
        to_delete = [i for i in ids if i in present]
        if to_delete:
            self._store.delete(to_delete)

    # ----------------------------------------------------------------- search
    async def search(
        self, query: str, k: int, source: str | None = None
    ) -> list[tuple[Document, float]]:
        """Return the ``k`` nearest chunks to ``query`` with their L2 distances.

        Args:
            query: Natural-language search text.
            k: Number of chunks to return.
            source: Optionally restrict results to one document.

        Raises:
            LLMError: If embedding the query fails.
        """
        if self.is_empty:
            return []
        try:
            vector = await self._embeddings.aembed_query(query)
        except Exception as exc:
            logger.exception("Query embedding failed")
            raise LLMError(f"Embedding provider failed: {exc}") from exc

        def _search() -> list[tuple[Document, float]]:
            if self._store is None:
                return []
            kwargs: dict = {}
            if source is not None:
                # Flat index: scanning every vector before filtering is cheap
                # and guarantees we find the document's chunks.
                kwargs = {"filter": {"source": source}, "fetch_k": self.chunk_count}
            return self._store.similarity_search_with_score_by_vector(vector, k=k, **kwargs)

        async with self._lock:
            results = await asyncio.to_thread(_search)
        logger.debug("Search %r (source=%s) -> %d hit(s)", query, source, len(results))
        return [(doc, float(score)) for doc, score in results]
