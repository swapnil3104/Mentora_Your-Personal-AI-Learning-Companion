"""
OpenTelemetry & Arize Phoenix observability helpers for Mentora's RAG pipeline.

Tracing is completely opt-in via ``PHOENIX_ENABLED=true`` and degrades to a
no-op tracer when disabled or when OpenTelemetry / Phoenix packages are not
installed. Spans follow OpenInference semantic conventions so Arize Phoenix
renders chains, retrievers, embeddings, LLM calls, and documents natively.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

from app.core.config import settings
from app.core.logging import logger

try:
    from opentelemetry import trace
    from opentelemetry.trace import Status, StatusCode

    _OTEL_AVAILABLE = True
except ImportError:  # pragma: no cover
    trace = None  # type: ignore
    Status = None  # type: ignore
    StatusCode = None  # type: ignore
    _OTEL_AVAILABLE = False

_TRACING_INITIALIZED = False
_TRACER_NAME = "mentora.rag"


class _NoOpSpan:
    """Minimal span stub used when tracing is disabled or unavailable."""

    def set_attribute(self, key: str, value: Any) -> None:
        return None

    def set_status(self, status: Any, description: Optional[str] = None) -> None:
        return None

    def record_exception(self, exception: BaseException) -> None:
        return None


def init_tracing(
    force: bool = False,
    endpoint: Optional[str] = None,
    project_name: Optional[str] = None,
) -> bool:
    """
    Initialize OpenTelemetry tracing exporting to Arize Phoenix (OTLP HTTP).

    Returns True if tracing is active after this call, False otherwise.
    """
    global _TRACING_INITIALIZED

    if _TRACING_INITIALIZED:
        return True

    if not force and not settings.PHOENIX_ENABLED:
        logger.debug("Phoenix tracing is disabled (PHOENIX_ENABLED=false).")
        return False

    if not _OTEL_AVAILABLE:
        logger.warning(
            "Phoenix tracing requested, but opentelemetry packages are not installed."
        )
        return False

    target_endpoint = endpoint or settings.PHOENIX_COLLECTOR_ENDPOINT
    target_project = project_name or settings.PHOENIX_PROJECT_NAME

    try:
        from phoenix.otel import register

        register(
            project_name=target_project,
            endpoint=target_endpoint,
            auto_instrument=False,
        )
        _TRACING_INITIALIZED = True
        logger.info(
            f"Arize Phoenix tracing enabled (project='{target_project}', endpoint='{target_endpoint}')."
        )
        return True
    except ImportError:
        logger.warning(
            "arize-phoenix-otel not installed; attempting standard OTLP HTTP exporter fallback."
        )
    except Exception as e:
        logger.warning(f"Failed to register Arize Phoenix tracer: {e}")
        return False

    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        resource = Resource.create({"service.name": target_project})
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=target_endpoint))
        )
        trace.set_tracer_provider(provider)
        _TRACING_INITIALIZED = True
        logger.info(
            f"OTLP tracing enabled (project='{target_project}', endpoint='{target_endpoint}')."
        )
        return True
    except Exception as e:
        logger.warning(f"Failed to initialize OTLP fallback tracer: {e}")
        return False


def is_tracing_enabled() -> bool:
    return _TRACING_INITIALIZED and _OTEL_AVAILABLE


@contextmanager
def start_span(
    name: str,
    span_kind: str = "CHAIN",
    attributes: Optional[Dict[str, Any]] = None,
) -> Iterator[Any]:
    """
    Context manager that creates an OpenInference-annotated span when tracing
    is enabled, or yields a lightweight no-op span otherwise.
    """
    if not is_tracing_enabled():
        yield _NoOpSpan()
        return

    tracer = trace.get_tracer(_TRACER_NAME)
    with tracer.start_as_current_span(name) as span:
        set_attr(span, "openinference.span.kind", span_kind)
        if attributes:
            for k, v in attributes.items():
                set_attr(span, k, v)
        try:
            yield span
        except Exception as exc:
            record_error(span, exc)
            raise


def set_attr(span: Any, key: str, value: Any, max_len: int = 8000) -> None:
    """Safely attach a scalar or JSON-serialized attribute to a span."""
    if value is None or isinstance(span, _NoOpSpan):
        return
    try:
        if isinstance(value, (bool, int, float)):
            span.set_attribute(key, value)
        elif isinstance(value, str):
            span.set_attribute(key, value[:max_len] if len(value) > max_len else value)
        else:
            serialized = json.dumps(value, default=str, ensure_ascii=False)
            span.set_attribute(
                key, serialized[:max_len] if len(serialized) > max_len else serialized
            )
    except Exception:
        pass


def set_retrieval_documents(span: Any, chunks: List[Dict[str, Any]]) -> None:
    """Attach retrieved chunks following OpenInference document conventions."""
    if isinstance(span, _NoOpSpan) or not chunks:
        return
    for idx, chunk in enumerate(chunks):
        prefix = f"retrieval.documents.{idx}.document"
        set_attr(span, f"{prefix}.id", str(chunk.get("chunk_id", "")))
        set_attr(span, f"{prefix}.content", str(chunk.get("content", "")), max_len=2000)
        if "relevance_score" in chunk:
            set_attr(span, f"{prefix}.score", float(chunk["relevance_score"]))
        set_attr(
            span,
            f"{prefix}.metadata",
            {
                "document_id": chunk.get("document_id"),
                "filename": chunk.get("filename"),
                "page_number": chunk.get("page_number"),
                "token_count": chunk.get("token_count"),
            },
        )


def record_error(span: Any, exc: BaseException) -> None:
    """Mark span as errored and attach exception details."""
    if isinstance(span, _NoOpSpan) or not _OTEL_AVAILABLE:
        return
    try:
        span.record_exception(exc)
        span.set_status(Status(StatusCode.ERROR, str(exc)))
    except Exception:
        pass
