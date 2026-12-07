"""Document ingestion: validate, persist, load and split uploaded files.

Embedding and indexing happen in :mod:`app.vectorstore`; this module only turns
raw files into LangChain :class:`~langchain_core.documents.Document` chunks with
``source`` (file name) and ``page`` (1-based, PDFs only) metadata.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import BinaryIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.exceptions import (
    DocumentParseError,
    EmptyDocumentError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".txt", ".md"})
_COPY_CHUNK_BYTES = 1024 * 1024


def sanitize_filename(filename: str | None) -> str:
    """Strip any directory components and validate the file extension.

    Args:
        filename: The client-supplied file name.

    Returns:
        A bare file name that is safe to join onto the uploads directory.

    Raises:
        UnsupportedFileTypeError: If the name is empty or the extension is not
            one of :data:`SUPPORTED_EXTENSIONS`.
    """
    name = Path(filename or "").name.strip()
    if not name or name.startswith("."):
        raise UnsupportedFileTypeError("A file name with an extension is required.")
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{suffix or name}'. Allowed types: {allowed}."
        )
    return name


def save_upload(source: BinaryIO, destination: Path, max_bytes: int) -> int:
    """Stream an uploaded file to disk, enforcing a size limit.

    The file is written to a temporary sibling first and renamed into place only
    when complete, so a failed upload never leaves a partial file behind.

    Returns:
        The number of bytes written.

    Raises:
        FileTooLargeError: If the upload exceeds ``max_bytes``.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_name(f".{destination.name}.part")
    written = 0
    try:
        with tmp_path.open("wb") as out:
            while chunk := source.read(_COPY_CHUNK_BYTES):
                written += len(chunk)
                if written > max_bytes:
                    raise FileTooLargeError(
                        f"'{destination.name}' exceeds the {max_bytes // (1024 * 1024)} MB limit."
                    )
                out.write(chunk)
        tmp_path.replace(destination)
    finally:
        tmp_path.unlink(missing_ok=True)
    logger.info("Saved upload %s (%d bytes)", destination.name, written)
    return written


def load_file(path: Path) -> list[Document]:
    """Load a supported file into page-level documents.

    PDFs yield one document per page with a 1-based ``page`` number; text and
    Markdown files yield a single document with ``page=None``.

    Raises:
        UnsupportedFileTypeError: For unknown extensions.
        DocumentParseError: If the file cannot be read or decoded.
        EmptyDocumentError: If no text could be extracted.
    """
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        docs = _load_pdf(path)
    elif suffix in {".txt", ".md"}:
        docs = _load_text(path)
    else:
        raise UnsupportedFileTypeError(f"Unsupported file type '{suffix}'.")

    docs = [d for d in docs if d.page_content.strip()]
    if not docs:
        raise EmptyDocumentError(
            f"No extractable text found in '{path.name}'. "
            "Scanned PDFs need OCR before they can be ingested."
        )
    return docs


def _load_pdf(path: Path) -> list[Document]:
    try:
        reader = PdfReader(path)
        if reader.is_encrypted:
            raise DocumentParseError(f"'{path.name}' is encrypted and cannot be read.")
        return [
            Document(
                page_content=page.extract_text() or "",
                metadata={"source": path.name, "page": number},
            )
            for number, page in enumerate(reader.pages, start=1)
        ]
    except DocumentParseError:
        raise
    except (PdfReadError, OSError, ValueError) as exc:
        logger.warning("Failed to parse PDF %s: %s", path.name, exc)
        raise DocumentParseError(f"Could not read PDF '{path.name}': {exc}") from exc


def _load_text(path: Path) -> list[Document]:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    else:
        # latin-1 decodes any byte sequence, so it is the last-resort fallback.
        encodings = ("utf-8-sig", "latin-1")
    text: str | None = None
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise DocumentParseError(f"Could not decode '{path.name}'.")
    if "\x00" in text:
        raise DocumentParseError(f"'{path.name}' looks like a binary file, not text.")
    return [Document(page_content=text, metadata={"source": path.name, "page": None})]


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split page-level documents into overlapping chunks.

    Each chunk keeps its parent's metadata and gains a ``chunk_index``.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
    return chunks


async def load_and_split(path: Path, chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Load and split a file off the event loop (parsing is CPU-bound)."""

    def _work() -> list[Document]:
        docs = load_file(path)
        chunks = split_documents(docs, chunk_size, chunk_overlap)
        logger.info("Loaded %s: %d page(s) -> %d chunk(s)", path.name, len(docs), len(chunks))
        return chunks

    return await asyncio.to_thread(_work)
