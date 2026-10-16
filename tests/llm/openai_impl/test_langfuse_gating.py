"""Regression tests for the Langfuse gate in lightrag.llm.openai.

The gate must only enable Langfuse tracing for self-hosted instances:
- both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set, AND
- an explicit host is configured via LANGFUSE_BASE_URL or LANGFUSE_HOST, AND
- that host does not point to cloud.langfuse.com (strictly no cloud egress), AND
- LANGFUSE_ENABLE_TRACE is not explicitly disabled.

The gate runs at module import time, so each test reloads the module under a
controlled environment and the fixture restores the pristine module afterwards.
"""

import asyncio
import importlib
import os
import sys

import pytest

import lightrag.llm.openai as openai_module

LANGFUSE_ENV_VARS = (
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "LANGFUSE_BASE_URL",
    "LANGFUSE_ENABLE_TRACE",
)

DUMMY_KEYS = {
    "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
    "LANGFUSE_SECRET_KEY": "sk-lf-test",
}


@pytest.fixture
def reload_openai_module():
    """Reload lightrag.llm.openai with controlled Langfuse env vars.

    On teardown, restores the original environment and the module's original
    __dict__ contents (not another reload: re-executing the module would create
    new class objects, breaking identity for references other test modules
    imported at collection time, e.g. TransientBadRequestError).
    """
    saved_env = {key: os.environ.get(key) for key in LANGFUSE_ENV_VARS}
    saved_dict = openai_module.__dict__.copy()

    def _reload(**env):
        for key in LANGFUSE_ENV_VARS:
            os.environ.pop(key, None)
        for key, value in env.items():
            os.environ[key] = value
        return importlib.reload(openai_module)

    try:
        yield _reload
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        openai_module.__dict__.clear()
        openai_module.__dict__.update(saved_dict)


def test_disabled_without_keys(reload_openai_module):
    mod = reload_openai_module()
    assert mod.LANGFUSE_ENABLED is False


def test_disabled_when_host_missing(reload_openai_module):
    """Keys alone must not enable tracing: the SDK would default to the cloud."""
    mod = reload_openai_module(**DUMMY_KEYS)
    assert mod.LANGFUSE_ENABLED is False


def test_disabled_for_cloud_host(reload_openai_module):
    mod = reload_openai_module(
        **DUMMY_KEYS, LANGFUSE_HOST="https://cloud.langfuse.com"
    )
    assert mod.LANGFUSE_ENABLED is False


def test_disabled_for_cloud_base_url(reload_openai_module):
    """LANGFUSE_BASE_URL (the SDK's preferred variable) is checked too."""
    mod = reload_openai_module(
        **DUMMY_KEYS, LANGFUSE_BASE_URL="https://us.cloud.langfuse.com"
    )
    assert mod.LANGFUSE_ENABLED is False


def test_disabled_via_enable_trace_flag(reload_openai_module):
    mod = reload_openai_module(
        **DUMMY_KEYS,
        LANGFUSE_HOST="http://localhost:3000",
        LANGFUSE_ENABLE_TRACE="false",
    )
    assert mod.LANGFUSE_ENABLED is False


def test_enabled_for_self_hosted_instance(reload_openai_module):
    pytest.importorskip("langfuse")
    mod = reload_openai_module(**DUMMY_KEYS, LANGFUSE_HOST="http://localhost:3000")
    assert mod.LANGFUSE_ENABLED is True
    assert "langfuse.openai" in sys.modules

    import openai as openai_pkg

    client = mod.create_openai_async_client(
        use_azure=True,
        api_key="test-key",
        base_url="https://unit-test.openai.azure.com",
        azure_deployment="test-deployment",
        api_version="2024-08-01-preview",
    )
    try:
        assert isinstance(client, openai_pkg.AsyncAzureOpenAI)
    finally:
        asyncio.run(client.close())


def test_azure_factory_uses_module_level_class(reload_openai_module, monkeypatch):
    """The factory must use the module-level AsyncAzureOpenAI (the Langfuse
    wrapped one when enabled), not a local import of the plain class."""
    mod = reload_openai_module()
    captured = {}

    class _SentinelAzureClient:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(mod, "AsyncAzureOpenAI", _SentinelAzureClient)

    client = mod.create_openai_async_client(
        use_azure=True,
        api_key="test-key",
        base_url="https://unit-test.openai.azure.com",
        azure_deployment="test-deployment",
        api_version="2024-08-01-preview",
    )

    assert isinstance(client, _SentinelAzureClient)
    assert captured["api_key"] == "test-key"
    assert captured["azure_endpoint"] == "https://unit-test.openai.azure.com"
    assert captured["azure_deployment"] == "test-deployment"
    assert captured["api_version"] == "2024-08-01-preview"
