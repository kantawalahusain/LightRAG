"""Unit tests for workspace lifecycle API routes (Story 1.2)."""

# Break the import chain BEFORE any lightrag.api imports.
#
# workspace_routes.py has a lazy import of get_combined_auth_dependency inside
# create_workspace_routes(). That lazy import triggers:
#   lightrag.api.utils_api → lightrag.api.auth → AuthHandler() → global_args → parse_args()
#
# Pre-populate sys.modules with a functional mock of utils_api so the lazy import
# resolves to our fake without touching the real auth module.
import sys
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock

from fastapi import HTTPException, Request


def _fake_get_combined_auth_dependency(api_key=None):
    """Minimal functional replacement for get_combined_auth_dependency in tests."""

    async def _auth(request: Request):
        if api_key and request.headers.get("X-API-Key") != api_key:
            raise HTTPException(status_code=403, detail="Forbidden")

    return _auth


_utils_api_stub = ModuleType("lightrag.api.utils_api")
_utils_api_stub.get_combined_auth_dependency = _fake_get_combined_auth_dependency
sys.modules.setdefault("lightrag.api.utils_api", _utils_api_stub)

# Also break the ollama_api chain that runs when routers/__init__.py is imported.
_ollama_stub = ModuleType("lightrag.api.routers.ollama_api")
_ollama_stub.OllamaAPI = MagicMock(name="OllamaAPI")
sys.modules.setdefault("lightrag.api.routers.ollama_api", _ollama_stub)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from lightrag.api.routers.workspace_routes import create_workspace_routes  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_manager(registry=None):
    mgr = MagicMock()
    mgr.list_workspaces = MagicMock(return_value=list(registry or []))
    mgr.register_workspace = AsyncMock()
    mgr.delete_workspace = AsyncMock()
    return mgr


def _make_app(manager, api_key=None):
    app = FastAPI()
    app.include_router(create_workspace_routes(manager, api_key=api_key))
    return app


# ---------------------------------------------------------------------------
# POST /workspaces/init
# ---------------------------------------------------------------------------


class TestInitWorkspace:
    def test_success_returns_201(self):
        mgr = _make_manager()
        client = TestClient(_make_app(mgr))
        resp = client.post("/workspaces/init", json={"name": "project_alpha"})
        assert resp.status_code == 201
        mgr.register_workspace.assert_awaited_once_with("project_alpha")

    def test_success_response_body(self):
        mgr = _make_manager()
        client = TestClient(_make_app(mgr))
        resp = client.post("/workspaces/init", json={"name": "project_alpha"})
        data = resp.json()
        assert data["status"] == "created"
        assert data["name"] == "project_alpha"

    def test_duplicate_returns_409(self):
        mgr = _make_manager()
        mgr.register_workspace.side_effect = HTTPException(
            status_code=409, detail="Workspace 'project_alpha' already registered."
        )
        client = TestClient(_make_app(mgr))
        resp = client.post("/workspaces/init", json={"name": "project_alpha"})
        assert resp.status_code == 409

    def test_invalid_chars_returns_422(self):
        mgr = _make_manager()
        mgr.register_workspace.side_effect = HTTPException(
            status_code=422,
            detail="Invalid workspace name 'my workspace'. Only alphanumeric and underscore allowed.",
        )
        client = TestClient(_make_app(mgr))
        resp = client.post("/workspaces/init", json={"name": "my workspace"})
        assert resp.status_code == 422

    def test_reserved_name_returns_400(self):
        mgr = _make_manager()
        mgr.register_workspace.side_effect = HTTPException(
            status_code=400, detail="Workspace name 'default' is reserved."
        )
        client = TestClient(_make_app(mgr))
        resp = client.post("/workspaces/init", json={"name": "default"})
        assert resp.status_code == 400

    def test_missing_name_field_returns_422(self):
        mgr = _make_manager()
        client = TestClient(_make_app(mgr))
        resp = client.post("/workspaces/init", json={})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /workspaces
# ---------------------------------------------------------------------------


class TestListWorkspaces:
    def test_empty_registry_returns_default_only(self):
        mgr = _make_manager(registry=[])
        client = TestClient(_make_app(mgr))
        resp = client.get("/workspaces")
        assert resp.status_code == 200
        assert resp.json() == ["default"]

    def test_registered_workspaces_prepend_default(self):
        mgr = _make_manager(registry=["alpha", "beta"])
        client = TestClient(_make_app(mgr))
        resp = client.get("/workspaces")
        assert resp.status_code == 200
        assert resp.json() == ["default", "alpha", "beta"]

    def test_default_is_always_first(self):
        mgr = _make_manager(registry=["ws1", "ws2", "ws3"])
        client = TestClient(_make_app(mgr))
        resp = client.get("/workspaces")
        data = resp.json()
        assert data[0] == "default"
        assert len(data) == 4


# ---------------------------------------------------------------------------
# DELETE /workspaces/{name}
# ---------------------------------------------------------------------------


class TestDeleteWorkspace:
    def test_success_returns_200(self):
        mgr = _make_manager(registry=["alpha"])
        client = TestClient(_make_app(mgr))
        resp = client.delete("/workspaces/alpha")
        assert resp.status_code == 200
        mgr.delete_workspace.assert_awaited_once_with("alpha")

    def test_success_response_body(self):
        mgr = _make_manager(registry=["alpha"])
        client = TestClient(_make_app(mgr))
        resp = client.delete("/workspaces/alpha")
        data = resp.json()
        assert data["status"] == "deleted"
        assert data["name"] == "alpha"

    def test_delete_default_returns_400(self):
        mgr = _make_manager()
        mgr.delete_workspace.side_effect = HTTPException(
            status_code=400, detail="Cannot delete the default workspace."
        )
        client = TestClient(_make_app(mgr))
        resp = client.delete("/workspaces/default")
        assert resp.status_code == 400

    def test_delete_nonexistent_returns_404(self):
        mgr = _make_manager()
        mgr.delete_workspace.side_effect = HTTPException(
            status_code=404, detail="Workspace 'nonexistent' not found."
        )
        client = TestClient(_make_app(mgr))
        resp = client.delete("/workspaces/nonexistent")
        assert resp.status_code == 404

    def test_delete_busy_pipeline_returns_409(self):
        mgr = _make_manager(registry=["alpha"])
        mgr.delete_workspace.side_effect = HTTPException(
            status_code=409,
            detail="Pipeline is active. Call POST /documents/cancel_pipeline first.",
        )
        client = TestClient(_make_app(mgr))
        resp = client.delete("/workspaces/alpha")
        assert resp.status_code == 409
        assert "cancel_pipeline" in resp.json()["detail"]


# ---------------------------------------------------------------------------
# Auth protection (AC 10)
# ---------------------------------------------------------------------------


class TestAuthProtection:
    def test_no_auth_returns_403_when_api_key_set(self):
        mgr = _make_manager()
        client = TestClient(_make_app(mgr, api_key="secret"))
        resp = client.post("/workspaces/init", json={"name": "alpha"})
        assert resp.status_code == 403

    def test_valid_api_key_passes(self):
        mgr = _make_manager()
        client = TestClient(_make_app(mgr, api_key="secret"))
        resp = client.post(
            "/workspaces/init",
            json={"name": "alpha"},
            headers={"X-API-Key": "secret"},
        )
        assert resp.status_code == 201

    def test_no_auth_required_when_api_key_not_set(self):
        mgr = _make_manager()
        client = TestClient(_make_app(mgr, api_key=None))
        resp = client.post("/workspaces/init", json={"name": "alpha"})
        assert resp.status_code == 201
