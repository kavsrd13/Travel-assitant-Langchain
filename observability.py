"""Initialize optional OpenTelemetry / LangSmith tracing once per process."""

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

_configured = False


def configure_observability() -> None:
    """Configure OpenTelemetry tracer provider once per application process."""
    global _configured
    if _configured:
        return

    resource = Resource.create({"service.name": "travel-assistant-langchain"})
    provider = TracerProvider(resource=resource)

    if os.getenv("ENABLE_CONSOLE_EXPORTERS", "").strip().lower() in {"1", "true", "yes", "on"}:
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    _configured = True
