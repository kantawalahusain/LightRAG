"""Per-request LLM token usage (one record per LLM call), returned by ``/query`` as ``usage``.

No-op unless a request opened a collector with ``track_request()``.
"""

from __future__ import annotations

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

SCHEMA_VERSION = 1

# Role name -> step name in the usage payload.
_ROLE_STEPS = {"keyword": "keywords", "query": "answer"}

# Bindings whose adapters accept ``token_tracker``. Others (ollama, lollms,
# bedrock) would reject the extra kwarg, so their calls are reported as no_usage.
_TRACKER_BINDINGS = {"openai", "azure_openai", "gemini"}


@dataclass
class _CallTokens:
    """``token_tracker`` sink for exactly one LLM call (filled by the adapter)."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    reported: bool = False

    def add_usage(self, token_counts: dict[str, Any]) -> None:
        # Called once per successful provider response. Values the provider did not
        # report stay None (never 0), so a missing count is not mistaken for zero.
        self.input_tokens = _count(token_counts.get("prompt_tokens"))
        self.output_tokens = _count(token_counts.get("completion_tokens"))
        self.cached_tokens = _count(token_counts.get("cached_tokens"))
        self.reported = True


@dataclass
class _CallRecord:
    step: str
    provider: str | None
    model: str | None
    tokens: _CallTokens | None = None
    llm_cache_hit: bool = False
    status: str = "ok"  # ok | no_usage | error

    def to_payload(self) -> dict[str, Any]:
        tokens = self.tokens
        if self.llm_cache_hit:
            # Served from LightRAG's LLM cache: nothing was spent.
            inp, out, cached, status = 0, 0, 0, "ok"
        elif tokens is not None and tokens.reported:
            inp, out, cached, status = (
                tokens.input_tokens,
                tokens.output_tokens,
                tokens.cached_tokens,
                self.status,
            )
        else:
            inp, out, cached = None, None, None
            status = "error" if self.status == "error" else "no_usage"
        return {
            "component": "lightrag",
            "step": self.step,
            "provider": self.provider,
            "model": self.model,
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read_tokens": cached,
            "llm_cache_hit": self.llm_cache_hit,
            "status": status,
        }


@dataclass
class RequestUsage:
    calls: list[_CallRecord] = field(default_factory=list)

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "calls": [call.to_payload() for call in self.calls],
        }


_current: contextvars.ContextVar[RequestUsage | None] = contextvars.ContextVar(
    "lightrag_request_usage", default=None
)


@contextmanager
def track_request() -> Iterator[RequestUsage]:
    """Collect the LLM usage of one request; yields the collector."""
    usage = RequestUsage()
    token = _current.set(usage)
    try:
        yield usage
    finally:
        _current.reset(token)


def _count(value: Any) -> int | None:
    # bool is an int subclass; a provider never reports tokens as True/False.
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _step(role: str) -> str:
    return _ROLE_STEPS.get(role, role)


def record_cache_hit(role: str, identity: dict[str, Any] | None) -> None:
    """Record a role call answered from LightRAG's LLM cache (no provider call)."""
    usage = _current.get()
    if usage is None:
        return
    identity = identity or {}
    usage.calls.append(
        _CallRecord(
            step=_step(role),
            provider=identity.get("binding"),
            model=identity.get("model"),
            llm_cache_hit=True,
        )
    )


def tracked_role_func(
    role: str,
    func: Callable[..., Any],
    identity: dict[str, Any],
) -> Callable[..., Any]:
    """Wrap a role LLM function so each call is recorded in the open collector."""

    async def wrapper(*args: Any, **kwargs: Any) -> Any:
        usage = _current.get()
        if usage is None:
            return await func(*args, **kwargs)
        binding = identity.get("binding")
        record = _CallRecord(step=_step(role), provider=binding, model=identity.get("model"))
        if binding in _TRACKER_BINDINGS and "token_tracker" not in kwargs:
            record.tokens = _CallTokens()
            kwargs["token_tracker"] = record.tokens
        usage.calls.append(record)
        try:
            return await func(*args, **kwargs)
        except BaseException:
            record.status = "error"
            raise

    return wrapper
