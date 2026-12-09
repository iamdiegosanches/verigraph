import contextvars
import json
import os
from contextlib import nullcontext
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

from .store import Store

_root_span: contextvars.ContextVar[trace.Span | None] = contextvars.ContextVar(
    "verigraph_root_span", default=None
)
_root_token: contextvars.ContextVar[contextvars.Token | None] = contextvars.ContextVar(
    "verigraph_root_token", default=None
)


class Telemetry:
    def __init__(self, store: Store) -> None:
        self.store = store
        if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
            provider = TracerProvider(resource=Resource.create({"service.name": "verigraph-rag"}))
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
            trace.set_tracer_provider(provider)
        self.tracer = trace.get_tracer("verigraph")

    def start_trace(self, question: str) -> str:
        trace_id = self.store.create_trace(question)
        span = self.tracer.start_span(
            "verigraph.query",
            attributes={"verigraph.trace_id": trace_id, "gen_ai.prompt": question},
        )
        token = _root_span.set(span)
        _root_token.set(token)
        return trace_id

    def record(self, trace_id: str, name: str, payload: dict[str, Any], duration_ms: float) -> None:
        self.store.add_trace_event(trace_id, name, payload, duration_ms)
        parent = _root_span.get()
        span_context = trace.set_span_in_context(parent) if parent else None
        manager = (
            self.tracer.start_as_current_span(name, context=span_context)
            if span_context is not None
            else nullcontext(None)
        )
        with manager as span:
            if span:
                span.set_attribute("verigraph.duration_ms", duration_ms)
                span.set_attribute(
                    "verigraph.payload", json.dumps(payload, ensure_ascii=False)[:12000]
                )

    def finish(self, trace_id: str, status: str, duration_ms: float) -> None:
        self.store.finish_trace(trace_id, status, duration_ms)
        span = _root_span.get()
        if span:
            span.set_attribute("verigraph.status", status)
            span.set_attribute("verigraph.duration_ms", duration_ms)
            span.end()
            token = _root_token.get()
            if token is not None:
                _root_span.reset(token)
                _root_token.set(None)
