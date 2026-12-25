"""Thread-safe hierarchical span tracer with ContextVar propagation across executors."""
from __future__ import annotations

import concurrent.futures
import contextvars
import logging
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, TypeVar

from app.contracts import SpanStatus, TraceSpan
from app.telemetry.logging import (
    ctx_environment,
    ctx_request_id,
    ctx_run_tag,
    ctx_session_id,
    ctx_span_id,
    ctx_trace_id,
    log_event,
    redact_dict,
)

T = TypeVar("T")


def new_request_id() -> str:
    return f"req_{uuid.uuid4().hex[:12]}"


def new_event_id() -> str:
    return f"ev_{uuid.uuid4().hex[:12]}"


def new_span_id() -> str:
    return f"sp_{uuid.uuid4().hex[:10]}"


class RunSpanRecorder:
    """Thread-safe per-trace collector of hierarchical execution spans."""

    def __init__(
        self,
        *,
        trace_id: str,
        request_id: str = "",
        session_id: str = "",
        environment: str = "local",
        run_tag: str = "",
    ) -> None:
        self.trace_id = trace_id
        self.request_id = request_id or new_request_id()
        self.session_id = session_id
        self.environment = environment
        self.run_tag = run_tag
        self.t0_perf = time.perf_counter()
        self._lock = threading.Lock()
        self._spans: list[TraceSpan] = []

    def record(self, span: TraceSpan) -> None:
        with self._lock:
            self._spans.append(span)

    def spans(self) -> list[TraceSpan]:
        with self._lock:
            return sorted(self._spans, key=lambda s: (s.start_offset_ms, s.span_id))

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self.t0_perf) * 1000.0, 2)


ctx_span_recorder: contextvars.ContextVar[RunSpanRecorder | None] = contextvars.ContextVar(
    "kairo_span_recorder", default=None
)


class ActiveSpan:
    """Mutable handle yielded inside `trace_span(...)`."""

    def __init__(
        self,
        *,
        span_id: str,
        parent_span_id: str | None,
        component: str,
        operation: str,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        self.span_id = span_id
        self.parent_span_id = parent_span_id
        self.component = component
        self.operation = operation
        self.status: SpanStatus = "ok"
        self.attributes: dict[str, Any] = dict(attributes or {})
        self.error: str | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def set_attributes(self, **kwargs: Any) -> None:
        self.attributes.update(kwargs)

    def set_status(self, status: SpanStatus) -> None:
        self.status = status

    def set_error(self, error: str) -> None:
        self.error = error
        self.status = "error"


@contextmanager
def bind_request_context(
    *,
    request_id: str = "",
    trace_id: str = "",
    session_id: str = "",
    environment: str = "",
    run_tag: str = "",
    recorder: RunSpanRecorder | None = None,
) -> Iterator[None]:
    """Bind correlation ContextVars for the duration of a request or orchestrator run."""
    tokens: list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]] = []
    try:
        if request_id:
            tokens.append((ctx_request_id, ctx_request_id.set(request_id)))
        if trace_id:
            tokens.append((ctx_trace_id, ctx_trace_id.set(trace_id)))
        if session_id:
            tokens.append((ctx_session_id, ctx_session_id.set(session_id)))
        if environment:
            tokens.append((ctx_environment, ctx_environment.set(environment)))
        if run_tag:
            tokens.append((ctx_run_tag, ctx_run_tag.set(run_tag)))
        if recorder is not None:
            tokens.append((ctx_span_recorder, ctx_span_recorder.set(recorder)))
        yield
    finally:
        for var, tok in reversed(tokens):
            var.reset(tok)


@contextmanager
def trace_span(
    component: str,
    operation: str,
    *,
    attributes: dict[str, Any] | None = None,
    level: int = logging.INFO,
    emit_log: bool = True,
) -> Iterator[ActiveSpan]:
    """Measure a component operation, record a TraceSpan if a recorder is active, and log completion."""
    recorder = ctx_span_recorder.get()
    parent_span_id = ctx_span_id.get() or None
    span_id = new_span_id()
    span = ActiveSpan(
        span_id=span_id,
        parent_span_id=parent_span_id,
        component=component,
        operation=operation,
        attributes=attributes,
    )
    started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    t0 = time.perf_counter()
    start_offset_ms = round((t0 - recorder.t0_perf) * 1000.0, 2) if recorder is not None else 0.0
    tok = ctx_span_id.set(span_id)
    raised = False
    try:
        yield span
    except Exception as exc:
        raised = True
        span.status = "error"
        span.error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        safe_attrs = redact_dict(span.attributes)
        if recorder is not None:
            recorder.record(
                TraceSpan(
                    span_id=span_id,
                    parent_span_id=parent_span_id,
                    trace_id=recorder.trace_id,
                    request_id=recorder.request_id,
                    component=component,
                    operation=operation,
                    started_at=started_at,
                    start_offset_ms=start_offset_ms,
                    duration_ms=duration_ms,
                    status=span.status,
                    attributes=safe_attrs,
                    error=span.error,
                )
            )
        if emit_log:
            log_level = logging.ERROR if raised or span.status == "error" else level
            if span.status in ("blocked", "fallback") and log_level < logging.WARNING:
                log_level = logging.WARNING
            log_fields = dict(safe_attrs)
            log_fields["status"] = span.status
            if span.error:
                log_fields["error"] = span.error
            log_event(
                component,
                operation,
                level=log_level,
                duration_ms=duration_ms,
                parent_span_id=parent_span_id,
                **log_fields,
            )
        ctx_span_id.reset(tok)


def submit_traced(
    pool: concurrent.futures.Executor,
    fn: Callable[..., T],
    /,
    *args: Any,
    **kwargs: Any,
) -> concurrent.futures.Future[T]:
    """Submit a callable to a ThreadPoolExecutor preserving all ContextVars (trace/request/span)."""
    ctx = contextvars.copy_context()
    return pool.submit(ctx.run, fn, *args, **kwargs)
