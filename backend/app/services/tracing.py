"""OpenTelemetry-compatible tracing + structured logging with correlation IDs.

Spans are created through the OpenTelemetry API. If the SDK is installed and
``OTEL_EXPORTER_OTLP_ENDPOINT`` is set, spans are exported via OTLP;
otherwise the API's no-op tracer is used and spans cost nothing.
"""

from __future__ import annotations

import contextvars
import json
import logging
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

from app.config import settings

correlation_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("correlation_id", default="-")

try:
    from opentelemetry import trace as _otel_trace
except ImportError:  # pragma: no cover - API is a hard dependency, but stay importable
    _otel_trace = None

_tracer = None


def setup_tracing() -> str:
    """Configure the OTel SDK exporter if possible. Returns a status string."""
    global _tracer
    if _otel_trace is None:
        return "disabled (opentelemetry-api missing)"
    status = "api-only (no exporter configured)"
    if settings.otel_endpoint:
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            provider = TracerProvider(resource=Resource.create({"service.name": settings.otel_service_name}))
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_endpoint)))
            _otel_trace.set_tracer_provider(provider)
            status = f"exporting to {settings.otel_endpoint}"
        except ImportError:
            status = "api-only (install opentelemetry-sdk + opentelemetry-exporter-otlp to export)"
    _tracer = _otel_trace.get_tracer("rag.agents")
    return status


def _get_tracer():
    global _tracer
    if _tracer is None and _otel_trace is not None:
        _tracer = _otel_trace.get_tracer("rag.agents")
    return _tracer


@contextmanager
def span(name: str, attributes: Optional[Dict[str, Any]] = None) -> Iterator[Any]:
    tracer = _get_tracer()
    if tracer is None:
        yield None
        return
    attrs = {"correlation_id": correlation_id_var.get()}
    for k, v in (attributes or {}).items():
        if v is not None:
            attrs[k] = v if isinstance(v, (str, int, float, bool)) else str(v)
    with tracer.start_as_current_span(name, attributes=attrs) as s:
        yield s


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "correlation_id": correlation_id_var.get(),
        }
        for key in ("run_id", "agent_id", "tool", "workspace_id"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(json_logs: bool = False) -> None:
    root = logging.getLogger()
    handler = logging.StreamHandler()
    if json_logs:
        handler.setFormatter(JsonLogFormatter())
    else:
        class _Fmt(logging.Formatter):
            def format(self, record):
                record.correlation_id = correlation_id_var.get()
                return super().format(record)
        handler.setFormatter(_Fmt("%(asctime)s [%(name)s] %(levelname)s [%(correlation_id)s]: %(message)s"))
    root.handlers = [handler]
    root.setLevel(logging.INFO)
