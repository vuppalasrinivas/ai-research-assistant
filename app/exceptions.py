"""Domain exceptions, each carrying the HTTP status the API should return."""

from __future__ import annotations


class AppError(Exception):
    """Base class for errors that map cleanly onto an HTTP response."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UnsupportedFileTypeError(AppError):
    """The uploaded file has an extension we cannot ingest."""

    status_code = 415
    error_code = "unsupported_file_type"


class FileTooLargeError(AppError):
    """The uploaded file exceeds the configured size limit."""

    status_code = 413
    error_code = "file_too_large"


class EmptyDocumentError(AppError):
    """The file was readable but contained no extractable text."""

    status_code = 422
    error_code = "empty_document"


class DocumentParseError(AppError):
    """The file could not be parsed (corrupt PDF, bad encoding, ...)."""

    status_code = 422
    error_code = "document_parse_error"


class DocumentNotFoundError(AppError):
    """A referenced document is not present in the index."""

    status_code = 404
    error_code = "document_not_found"


class LLMError(AppError):
    """The LLM or embedding provider failed (network, auth, rate limit, ...)."""

    status_code = 502
    error_code = "llm_provider_error"


class ServiceNotReadyError(AppError):
    """The service started without its dependencies (e.g. missing API key)."""

    status_code = 503
    error_code = "service_not_ready"
