"""Offline tests for per-request LLM token usage (``/query`` -> ``usage``)."""

import asyncio
import contextvars
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from lightrag import LightRAG, RoleLLMConfig
from lightrag.llm.openai import _cached_prompt_tokens
from lightrag.usage_tracking import record_cache_hit, track_request, tracked_role_func
from lightrag.utils import EmbeddingFunc, Tokenizer, priority_limit_async_func_call

pytestmark = pytest.mark.offline

OPENAI = {"binding": "openai", "model": "gpt-4o-mini"}


async def _adapter(prompt, token_tracker=None, **_kwargs):
    """Fake provider adapter: reports usage the way openai_complete_if_cache does."""
    if token_tracker is not None:
        token_tracker.add_usage(
            {"prompt_tokens": 650, "completion_tokens": 35, "total_tokens": 685,
             "cached_tokens": 128}
        )
    return "answer"


@pytest.mark.asyncio
async def test_no_collector_passes_through_without_tracker():
    seen = {}

    async def func(prompt, **kwargs):
        seen.update(kwargs)
        return "ok"

    assert await tracked_role_func("query", func, OPENAI)("q") == "ok"
    assert "token_tracker" not in seen


@pytest.mark.asyncio
async def test_records_tokens_per_call_with_configured_model():
    keyword = tracked_role_func("keyword", _adapter, OPENAI)
    query = tracked_role_func("query", _adapter, OPENAI)
    with track_request() as usage:
        await keyword("kw prompt")
        await query("answer prompt")
    payload = usage.to_payload()
    assert payload["schema_version"] == 1
    assert [c["step"] for c in payload["calls"]] == ["keywords", "answer"]
    first = payload["calls"][0]
    assert first == {
        "component": "lightrag", "step": "keywords", "provider": "openai",
        "model": "gpt-4o-mini", "input_tokens": 650, "output_tokens": 35,
        "cache_read_tokens": 128, "llm_cache_hit": False, "status": "ok",
    }


@pytest.mark.asyncio
async def test_unsupported_binding_gets_no_tracker_and_reports_no_usage():
    seen = {}

    async def ollama(prompt, **kwargs):
        seen.update(kwargs)
        return "ok"

    func = tracked_role_func("query", ollama, {"binding": "ollama", "model": "m"})
    with track_request() as usage:
        await func("q")
    assert "token_tracker" not in seen  # ollama adapter would reject the kwarg
    call = usage.to_payload()["calls"][0]
    assert call["status"] == "no_usage"
    assert call["input_tokens"] is None and call["output_tokens"] is None


@pytest.mark.asyncio
async def test_provider_without_usage_is_no_usage_not_zero():
    async def silent(prompt, token_tracker=None, **_kwargs):
        return "ok"  # provider returned no usage block

    with track_request() as usage:
        await tracked_role_func("query", silent, OPENAI)("q")
    call = usage.to_payload()["calls"][0]
    assert call["status"] == "no_usage"
    assert call["input_tokens"] is None


@pytest.mark.asyncio
async def test_failed_call_is_recorded_as_error_and_reraised():
    async def boom(prompt, **_kwargs):
        raise RuntimeError("provider down")

    with track_request() as usage:
        with pytest.raises(RuntimeError):
            await tracked_role_func("query", boom, OPENAI)("q")
    call = usage.to_payload()["calls"][0]
    assert call["status"] == "error" and call["input_tokens"] is None


@pytest.mark.asyncio
async def test_cache_hit_reports_zero_tokens():
    with track_request() as usage:
        record_cache_hit("keyword", OPENAI)
    call = usage.to_payload()["calls"][0]
    assert call["llm_cache_hit"] is True
    assert (call["input_tokens"], call["output_tokens"], call["status"]) == (0, 0, "ok")


def test_cache_hit_without_collector_is_noop():
    record_cache_hit("query", OPENAI)  # must not raise


@pytest.mark.asyncio
async def test_sink_crosses_the_priority_queue_boundary():
    # The real LLM call runs in a queue worker task, outside the request context.
    # The per-call sink travels as a kwarg, so usage is still recorded.
    queued = priority_limit_async_func_call(2, queue_name="test usage")(_adapter)
    func = tracked_role_func("query", queued, OPENAI)
    try:
        with track_request() as usage:
            await func("q")
    finally:
        await queued.shutdown()
    assert usage.to_payload()["calls"][0]["input_tokens"] == 650


@pytest.mark.asyncio
async def test_concurrent_requests_do_not_mix():
    func = tracked_role_func("query", _adapter, OPENAI)

    async def one_request(n_calls):
        with track_request() as usage:
            for _ in range(n_calls):
                await func("q")
                await asyncio.sleep(0)
        return len(usage.calls)

    assert await asyncio.gather(one_request(1), one_request(3)) == [1, 3]


@pytest.mark.parametrize(
    "usage_obj, expected",
    [
        (SimpleNamespace(prompt_tokens_details=SimpleNamespace(cached_tokens=64)), 64),
        (SimpleNamespace(prompt_tokens_details=None), None),
        (SimpleNamespace(), None),
    ],
)
def test_openai_cached_prompt_tokens(usage_obj, expected):
    assert _cached_prompt_tokens(usage_obj) == expected


class _Tok:
    def encode(self, content):
        return [ord(c) for c in content]

    def decode(self, tokens):
        return "".join(chr(t) for t in tokens)


async def _embed(texts):
    return np.random.rand(len(texts), 16)


@pytest.mark.asyncio
async def test_lightrag_role_funcs_report_role_binding_and_model(tmp_path):
    rag = LightRAG(
        working_dir=str(tmp_path / "usage"),
        workspace="usage",
        llm_model_func=_adapter,
        llm_model_name="base-model",
        embedding_func=EmbeddingFunc(embedding_dim=16, max_token_size=4096, func=_embed),
        tokenizer=Tokenizer("mock", _Tok()),
        role_llm_configs={
            "query": RoleLLMConfig(
                func=_adapter, metadata={"binding": "azure_openai", "model": "my-deploy"}
            )
        },
    )
    funcs = rag._build_global_config()["role_llm_funcs"]
    # The queue wrapper exposed on the instance is untouched.
    assert rag.role_llm_funcs["query"] is rag._role_llm_states["query"].wrapped
    with track_request() as usage:
        await funcs["query"]("q")
    call = usage.to_payload()["calls"][0]
    assert (call["provider"], call["model"], call["input_tokens"]) == (
        "azure_openai", "my-deploy", 650)


def test_query_route_returns_usage(monkeypatch):
    import sys

    # The API package parses sys.argv on import (server CLI); keep pytest's args out.
    monkeypatch.setattr(sys, "argv", ["pytest"])
    from lightrag.api.routers.query_routes import create_query_routes

    func = tracked_role_func("query", _adapter, OPENAI)

    async def fake_aquery_llm(query, param):
        record_cache_hit("keyword", OPENAI)
        await func("q")
        return {"llm_response": {"content": "the answer"}, "data": {}}

    rag = MagicMock()
    rag.aquery_llm = AsyncMock(side_effect=fake_aquery_llm)
    app = FastAPI()
    app.include_router(create_query_routes(lambda _req: rag, api_key=None, top_k=10))
    body = TestClient(app).post("/query", json={"query": "what is x?"}).json()
    assert body["response"] == "the answer"
    steps = [(c["step"], c["llm_cache_hit"]) for c in body["usage"]["calls"]]
    assert steps == [("keywords", True), ("answer", False)]
    assert body["usage"]["calls"][1]["input_tokens"] == 650
    assert "the answer" not in str(body["usage"])  # numbers/ids only


_request_marker = contextvars.ContextVar("request_marker", default=None)


@pytest.mark.asyncio
async def test_queued_call_runs_in_callers_context():
    # Trace context (OpenTelemetry/Langfuse) lives in contextvars; the queue worker
    # must run each call in the context of the request that queued it.
    async def read_marker(**_kwargs):
        return _request_marker.get()

    queued = priority_limit_async_func_call(1, queue_name="test ctx")(read_marker)

    async def request(name):
        _request_marker.set(name)
        return await queued()

    try:
        assert await asyncio.gather(request("a"), request("b")) == ["a", "b"]
    finally:
        await queued.shutdown()
