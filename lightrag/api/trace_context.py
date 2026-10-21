"""Make an incoming W3C ``traceparent`` the active OpenTelemetry context, so traced
LLM calls (Langfuse integration) nest under the caller's trace."""

from __future__ import annotations

from typing import Any

try:
    from opentelemetry import context as otel_context
    from opentelemetry import propagate
except ImportError:  # observability extra not installed
    otel_context = None
    propagate = None


def tracing_available() -> bool:
    return propagate is not None


class TraceContextMiddleware:
    """Pure ASGI middleware, so the context reaches the endpoint's own task."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        carrier = {
            key.decode("latin-1"): value.decode("latin-1")
            for key, value in scope.get("headers") or []
            if key in (b"traceparent", b"tracestate")
        }
        if "traceparent" not in carrier:
            await self.app(scope, receive, send)
            return
        token = otel_context.attach(propagate.extract(carrier))
        try:
            await self.app(scope, receive, send)
        finally:
            otel_context.detach(token)
