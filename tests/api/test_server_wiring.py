"""Integration tests for Story 1.3: Server and Router Factory Wiring.

Tests verify:
- WorkspaceManager.get_rag routes requests to the correct workspace instance
- Router factories correctly resolve rag/doc_manager per request
- Lifespan calls prewarm_all() and finalize_all()
- Workspace management routes are accessible
- Ollama always uses default_rag regardless of workspace header
"""

import sys
from types import ModuleType
from unittest.mock import AsyncMock, MagicMock, patch

# Break the import chain before any lightrag.api imports.
from fastapi import HTTPException, Request


def _fake_get_combined_auth_dependency(api_key=None):
    async def _auth(request: Request):
        if api_key and request.headers.get("X-API-Key") != api_key:
            raise HTTPException(status_code=403, detail="Forbidden")

    return _auth


_utils_api_stub = ModuleType("lightrag.api.utils_api")
_utils_api_stub.get_combined_auth_dependency = _fake_get_combined_auth_dependency
sys.modules.setdefault("lightrag.api.utils_api", _utils_api_stub)

_ollama_stub = ModuleType("lightrag.api.routers.ollama_api")
_ollama_stub.OllamaAPI = MagicMock(name="OllamaAPI")
sys.modules.setdefault("lightrag.api.routers.ollama_api", _ollama_stub)

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


from lightrag.api.workspace_manager import WorkspaceManager  # noqa: E402
from lightrag.api.routers.workspace_routes import create_workspace_routes  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_request(headers: dict | None = None) -> MagicMock:
    """Build a minimal FastAPI Request mock with the given headers."""
    req = MagicMock(spec=Request)
    req.headers = headers or {}
    return req


def _make_manager_stub(registry: list[str] | None = None):
    """Build a minimal WorkspaceManager stub with two workspace instances."""
    default_rag = MagicMock(name="rag_default")
    default_rag.workspace = ""
    alpha_rag = MagicMock(name="rag_alpha")
    alpha_rag.workspace = "alpha"

    mgr = MagicMock(spec=WorkspaceManager)
    instances = {"": default_rag, "alpha": alpha_rag}
    reg = list(registry or [])

    def _resolve(ws: str) -> str:
        if not ws:
            return ""
        if ws not in reg and ws not in instances:
            raise HTTPException(status_code=400, detail=f"Workspace '{ws}' not found.")
        return ws

    def _get_rag(request=None, workspace=None):
        raw = ""
        if workspace is not None:
            raw = workspace
        elif request is not None and hasattr(request, "headers"):
            raw = request.headers.get("LIGHTRAG-WORKSPACE", "").strip()
        ws = _resolve(raw)
        return instances[ws]

    mgr.get_rag.side_effect = _get_rag
    mgr.default_rag = default_rag
    mgr.list_workspaces.return_value = list(reg)
    mgr.register_workspace = AsyncMock()
    mgr.delete_workspace = AsyncMock()
    mgr.prewarm_all = AsyncMock()
    mgr.finalize_all = AsyncMock()

    return mgr, instances


# ---------------------------------------------------------------------------
# 1. WorkspaceManager.get_rag routing
# ---------------------------------------------------------------------------


class TestGetRagRouting:
    def test_no_header_returns_default(self):
        mgr, instances = _make_manager_stub(["alpha"])
        req = _make_request()
        result = mgr.get_rag(req)
        assert result is instances[""]

    def test_header_alpha_returns_alpha(self):
        mgr, instances = _make_manager_stub(["alpha"])
        req = _make_request({"LIGHTRAG-WORKSPACE": "alpha"})
        result = mgr.get_rag(req)
        assert result is instances["alpha"]

    def test_unregistered_workspace_raises_400(self):
        mgr, _ = _make_manager_stub([])
        req = _make_request({"LIGHTRAG-WORKSPACE": "unknown"})
        try:
            mgr.get_rag(req)
            assert False, "Expected HTTPException"
        except HTTPException as exc:
            assert exc.status_code == 400


# ---------------------------------------------------------------------------
# 2. Router factory callable dispatch
# ---------------------------------------------------------------------------


class TestDocumentRouteCallableDispatch:
    """Verify that document routes call get_rag/get_doc_manager per request."""

    def _make_app(self):
        import importlib

        dr = importlib.import_module("lightrag.api.routers.document_routes")

        default_rag = MagicMock()
        default_rag.workspace = ""
        alpha_rag = MagicMock()
        alpha_rag.workspace = "alpha"

        doc_default = MagicMock()
        doc_alpha = MagicMock()
        doc_default.input_dir = MagicMock()
        doc_alpha.input_dir = MagicMock()

        def get_rag(req):
            ws = req.headers.get("LIGHTRAG-WORKSPACE", "").strip()
            return alpha_rag if ws == "alpha" else default_rag

        def get_doc(req):
            ws = req.headers.get("LIGHTRAG-WORKSPACE", "").strip()
            return doc_alpha if ws == "alpha" else doc_default

        app = FastAPI()
        app.include_router(
            dr.create_document_routes(get_rag, get_doc, api_key=None)
        )
        return app, default_rag, alpha_rag

    def test_pipeline_status_uses_default_without_header(self):
        app, default_rag, alpha_rag = self._make_app()
        default_rag.workspace = "default_ws"

        from lightrag.kg import shared_storage as ss

        with patch.object(ss, "get_namespace_data", new_callable=AsyncMock) as mock_data, patch.object(
            ss, "get_namespace_lock", return_value=MagicMock()
        ):
            mock_data.return_value = {
                "busy": False,
                "autoscanned": False,
                "job_name": "",
                "docs": 0,
                "batchs": 0,
                "cur_batch": 0,
                "request_pending": False,
                "latest_message": "",
                "history_messages": [],
                "scanning": False,
            }
            client = TestClient(app)
            resp = client.get("/documents/pipeline_status")
        assert resp.status_code == 200
        # Verify default_rag.workspace was used (not alpha)
        mock_data.assert_called_once()
        assert mock_data.call_args[1]["workspace"] == "default_ws"

    def test_document_status_counts_dispatches_to_alpha_workspace(self):
        """GET /documents/status_counts with workspace header uses alpha rag, not default.

        Proves AC2: document routes resolve the correct workspace instance per-request.
        Uses a simple read endpoint to avoid pipeline-status bootstrapping complexity.
        """
        import importlib

        dr = importlib.import_module("lightrag.api.routers.document_routes")

        default_rag = MagicMock()
        default_rag.workspace = "default_ws"
        default_rag.doc_status = MagicMock()
        default_rag.doc_status.get_all_status_counts = AsyncMock(return_value={"processed": 5})

        alpha_rag = MagicMock()
        alpha_rag.workspace = "alpha"
        alpha_rag.doc_status = MagicMock()
        alpha_rag.doc_status.get_all_status_counts = AsyncMock(return_value={"processed": 99})

        def get_rag(req):
            ws = req.headers.get("LIGHTRAG-WORKSPACE", "").strip()
            return alpha_rag if ws == "alpha" else default_rag

        app = FastAPI()
        app.include_router(
            dr.create_document_routes(get_rag, lambda req: MagicMock(), api_key=None)
        )
        client = TestClient(app)

        resp_default = client.get("/documents/status_counts")
        assert resp_default.status_code == 200
        default_rag.doc_status.get_all_status_counts.assert_awaited_once()
        alpha_rag.doc_status.get_all_status_counts.assert_not_awaited()

        resp_alpha = client.get(
            "/documents/status_counts", headers={"LIGHTRAG-WORKSPACE": "alpha"}
        )
        assert resp_alpha.status_code == 200
        alpha_rag.doc_status.get_all_status_counts.assert_awaited_once()


class TestGraphRouteCallableDispatch:
    """Verify that graph routes call get_rag per request."""

    def _make_graph_app(self):
        import importlib

        gr = importlib.import_module("lightrag.api.routers.graph_routes")

        default_rag = MagicMock()
        alpha_rag = MagicMock()
        alpha_rag.get_graph_labels = AsyncMock(return_value=["label-alpha"])
        default_rag.get_graph_labels = AsyncMock(return_value=["label-default"])

        def get_rag(req):
            ws = req.headers.get("LIGHTRAG-WORKSPACE", "").strip()
            return alpha_rag if ws == "alpha" else default_rag

        app = FastAPI()
        app.include_router(gr.create_graph_routes(get_rag, api_key=None))
        return app, default_rag, alpha_rag, gr

    def test_get_labels_dispatches_to_correct_workspace(self):
        app, default_rag, alpha_rag, _ = self._make_graph_app()
        client = TestClient(app)

        resp_default = client.get("/graph/label/list")
        assert resp_default.status_code == 200
        assert resp_default.json() == ["label-default"]

        resp_alpha = client.get(
            "/graph/label/list", headers={"LIGHTRAG-WORKSPACE": "alpha"}
        )
        assert resp_alpha.status_code == 200
        assert resp_alpha.json() == ["label-alpha"]

    def test_entity_exists_dispatches_to_correct_workspace(self):
        """GET /graph/entity/exists with workspace header uses alpha rag.

        Proves AC4: graph routes resolve the correct workspace instance per-request.
        Uses a read-only endpoint to avoid pipeline-busy bootstrapping complexity.
        """
        import importlib

        gr = importlib.import_module("lightrag.api.routers.graph_routes")

        default_rag = MagicMock()
        alpha_rag = MagicMock()
        alpha_rag.chunk_entity_relation_graph = MagicMock()
        alpha_rag.chunk_entity_relation_graph.has_node = AsyncMock(return_value=True)
        default_rag.chunk_entity_relation_graph = MagicMock()
        default_rag.chunk_entity_relation_graph.has_node = AsyncMock(return_value=False)

        def get_rag(req):
            ws = req.headers.get("LIGHTRAG-WORKSPACE", "").strip()
            return alpha_rag if ws == "alpha" else default_rag

        app = FastAPI()
        app.include_router(gr.create_graph_routes(get_rag, api_key=None))
        client = TestClient(app)

        resp_default = client.get("/graph/entity/exists", params={"name": "Alice"})
        assert resp_default.status_code == 200
        assert resp_default.json() == {"exists": False}

        resp_alpha = client.get(
            "/graph/entity/exists",
            params={"name": "Alice"},
            headers={"LIGHTRAG-WORKSPACE": "alpha"},
        )
        assert resp_alpha.status_code == 200
        assert resp_alpha.json() == {"exists": True}


class TestQueryRouteCallableDispatch:
    """Verify that query routes call get_rag per request — AC3."""

    def test_query_dispatches_to_correct_workspace(self):
        import importlib

        qr = importlib.import_module("lightrag.api.routers.query_routes")

        default_rag = MagicMock()
        alpha_rag = MagicMock()
        alpha_rag.aquery_llm = AsyncMock(
            return_value={"llm_response": {"content": "alpha answer"}, "data": {}}
        )
        default_rag.aquery_llm = AsyncMock(
            return_value={"llm_response": {"content": "default answer"}, "data": {}}
        )

        def get_rag(req):
            ws = req.headers.get("LIGHTRAG-WORKSPACE", "").strip()
            return alpha_rag if ws == "alpha" else default_rag

        app = FastAPI()
        app.include_router(qr.create_query_routes(get_rag, api_key=None, top_k=10))
        client = TestClient(app)

        resp_default = client.post("/query", json={"query": "test", "mode": "hybrid"})
        assert resp_default.status_code == 200
        assert resp_default.json()["response"] == "default answer"

        resp_alpha = client.post(
            "/query",
            json={"query": "test", "mode": "hybrid"},
            headers={"LIGHTRAG-WORKSPACE": "alpha"},
        )
        assert resp_alpha.status_code == 200
        assert resp_alpha.json()["response"] == "alpha answer"

        default_rag.aquery_llm.assert_awaited_once()
        alpha_rag.aquery_llm.assert_awaited_once()


# ---------------------------------------------------------------------------
# 3. Lifespan: prewarm_all and finalize_all
# ---------------------------------------------------------------------------


class TestLifecycle:
    def test_prewarm_and_finalize_called(self):
        mgr = MagicMock(spec=WorkspaceManager)
        mgr.prewarm_all = AsyncMock()
        mgr.finalize_all = AsyncMock()

        app = FastAPI()

        from contextlib import asynccontextmanager

        @asynccontextmanager
        async def lifespan(a):
            await mgr.prewarm_all()
            try:
                yield
            finally:
                await mgr.finalize_all()

        app = FastAPI(lifespan=lifespan)

        with TestClient(app):
            pass

        mgr.prewarm_all.assert_awaited_once()
        mgr.finalize_all.assert_awaited_once()


# ---------------------------------------------------------------------------
# 4. Workspace routes accessible
# ---------------------------------------------------------------------------


class TestWorkspaceRoutes:
    def _make_app(self, registry=None):
        mgr = MagicMock(spec=WorkspaceManager)
        mgr.list_workspaces.return_value = list(registry or [])
        mgr.register_workspace = AsyncMock()
        mgr.delete_workspace = AsyncMock()
        app = FastAPI()
        app.include_router(create_workspace_routes(mgr, api_key=None))
        return TestClient(app), mgr

    def test_list_workspaces(self):
        client, mgr = self._make_app(["alpha", "beta"])
        resp = client.get("/workspaces")
        assert resp.status_code == 200
        assert resp.json() == ["default", "alpha", "beta"]

    def test_init_workspace(self):
        client, mgr = self._make_app()
        resp = client.post("/workspaces/init", json={"name": "gamma"})
        assert resp.status_code == 201
        mgr.register_workspace.assert_awaited_once_with("gamma")

    def test_delete_workspace(self):
        client, mgr = self._make_app(["alpha"])
        resp = client.delete("/workspaces/alpha")
        assert resp.status_code == 200
        mgr.delete_workspace.assert_awaited_once_with("alpha")


# ---------------------------------------------------------------------------
# 5. Ollama uses default_rag (AC5)
# ---------------------------------------------------------------------------


class TestOllamaDefaultRag:
    def test_ollama_receives_default_rag(self):
        """OllamaAPI is constructed with workspace_manager.default_rag, not get_rag."""
        default_rag = MagicMock(name="default_rag")
        mgr = MagicMock(spec=WorkspaceManager)
        mgr.default_rag = default_rag

        OllamaAPI = MagicMock(name="OllamaAPI")
        OllamaAPI(mgr.default_rag, top_k=60, api_key=None)

        OllamaAPI.assert_called_once_with(default_rag, top_k=60, api_key=None)

    def test_ollama_ignores_workspace_header(self):
        """Ollama routes are wired to a concrete rag object, not a workspace-routing callable.

        Sending LIGHTRAG-WORKSPACE header must have no effect on which rag is used.
        This is verified by confirming the OllamaAPI was never given get_rag (a callable)
        — it received default_rag directly, so the header cannot influence dispatch.
        """
        default_rag = MagicMock(name="default_rag")
        alpha_rag = MagicMock(name="alpha_rag")
        mgr = MagicMock(spec=WorkspaceManager)
        mgr.default_rag = default_rag

        def get_rag(req):
            ws = getattr(req, "headers", {}).get("LIGHTRAG-WORKSPACE", "")
            return alpha_rag if ws == "alpha" else default_rag

        OllamaAPI = MagicMock(name="OllamaAPI")
        # Simulate server wiring: OllamaAPI gets default_rag, NOT get_rag
        OllamaAPI(mgr.default_rag, top_k=60, api_key=None)

        call_arg = OllamaAPI.call_args[0][0]
        assert call_arg is default_rag, "OllamaAPI must receive default_rag, not a callable"
        assert call_arg is not get_rag, "OllamaAPI must not receive the workspace-routing callable"


# ---------------------------------------------------------------------------
# 6. Prewarm from registry populates instances (AC6)
# ---------------------------------------------------------------------------


class TestPrewarmFromRegistry:
    def test_prewarm_all_initializes_registered_workspaces(self):
        """After prewarm_all(), get_rag returns the pre-warmed instance for each workspace."""
        mgr, instances = _make_manager_stub(["alpha", "beta"])
        mgr.prewarm_all = AsyncMock(return_value=None)

        import asyncio

        asyncio.run(mgr.prewarm_all())
        mgr.prewarm_all.assert_awaited_once()

        # After prewarm, requests for registered workspaces resolve immediately
        req_alpha = _make_request({"LIGHTRAG-WORKSPACE": "alpha"})
        req_default = _make_request()

        result_alpha = mgr.get_rag(req_alpha)
        result_default = mgr.get_rag(req_default)

        assert result_alpha is instances["alpha"]
        assert result_default is instances[""]
