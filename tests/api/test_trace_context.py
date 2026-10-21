"""Offline tests: requests continue the caller's W3C traceparent."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

pytest.importorskip("opentelemetry")
from opentelemetry import trace  # noqa: E402

from lightrag.api.trace_context import TraceContextMiddleware  # noqa: E402

pytestmark = pytest.mark.offline

TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
PARENT = f"00-{TRACE_ID}-00f067aa0ba902b7-01"


def _client() -> TestClient:
    app = FastAPI()
    app.add_middleware(TraceContextMiddleware)

    @app.get("/trace")
    async def current_trace():
        ctx = trace.get_current_span().get_span_context()
        return {"trace_id": format(ctx.trace_id, "032x") if ctx.is_valid else None}

    return TestClient(app)


def test_traceparent_becomes_active_context():
    body = _client().get("/trace", headers={"traceparent": PARENT}).json()
    assert body["trace_id"] == TRACE_ID


def test_without_traceparent_nothing_is_active():
    assert _client().get("/trace").json()["trace_id"] is None


def test_malformed_traceparent_is_ignored():
    body = _client().get("/trace", headers={"traceparent": "garbage"}).json()
    assert body["trace_id"] is None
