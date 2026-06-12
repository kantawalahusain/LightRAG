"""Unit tests for WorkspaceManager (Story 1.1)."""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from lightrag.api.workspace_manager import WorkspaceManager, REGISTRY_FILE


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_args(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        working_dir=str(tmp_path),
        input_dir=str(tmp_path / "inputs"),
    )


def _make_manager(args, registry: list[str] | None = None) -> WorkspaceManager:
    """Build a WorkspaceManager with an empty rag_kwargs dict."""
    mgr = WorkspaceManager(args, rag_kwargs={})
    if registry is not None:
        mgr._registry = list(registry)
    return mgr


def _mock_rag():
    rag = MagicMock()
    rag.initialize_storages = AsyncMock()
    rag.check_and_migrate_data = AsyncMock()
    rag.finalize_storages = AsyncMock()
    for attr in [
        "full_docs", "text_chunks", "full_entities", "full_relations",
        "entity_chunks", "relation_chunks", "entities_vdb", "relationships_vdb",
        "chunks_vdb", "chunk_entity_relation_graph", "llm_response_cache", "doc_status",
    ]:
        storage = MagicMock()
        storage.drop = AsyncMock()
        setattr(rag, attr, storage)
    return rag


# ---------------------------------------------------------------------------
# Registry load / save (AC: 12, 13)
# ---------------------------------------------------------------------------


class TestRegistryIO:
    def test_load_registry_missing_file_returns_empty(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = WorkspaceManager(args, rag_kwargs={})
        assert mgr._registry == []

    def test_load_registry_existing_file(self, tmp_path):
        reg_path = tmp_path / REGISTRY_FILE
        reg_path.write_text(json.dumps(["alpha", "beta"]))
        args = _make_args(tmp_path)
        mgr = WorkspaceManager(args, rag_kwargs={})
        assert mgr._registry == ["alpha", "beta"]

    def test_load_registry_invalid_json_returns_empty(self, tmp_path):
        reg_path = tmp_path / REGISTRY_FILE
        reg_path.write_text("not-json")
        args = _make_args(tmp_path)
        mgr = WorkspaceManager(args, rag_kwargs={})
        assert mgr._registry == []

    def test_save_registry_round_trip(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha", "beta"])
        mgr._save_registry()
        reg_path = tmp_path / REGISTRY_FILE
        assert json.loads(reg_path.read_text()) == ["alpha", "beta"]

    def test_save_registry_atomic_via_replace(self, tmp_path, monkeypatch):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha"])
        replaced = {}
        original_replace = os.replace

        def capturing_replace(src, dst):
            replaced["src"] = str(src)
            replaced["dst"] = str(dst)
            original_replace(src, dst)

        monkeypatch.setattr(os, "replace", capturing_replace)
        mgr._save_registry()
        assert replaced["dst"] == str(tmp_path / REGISTRY_FILE)
        assert replaced["src"].endswith(".tmp")

    def test_list_workspaces_returns_copy(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha", "beta"])
        result = mgr.list_workspaces()
        assert result == ["alpha", "beta"]
        result.append("gamma")
        assert mgr._registry == ["alpha", "beta"]  # original unchanged


# ---------------------------------------------------------------------------
# _init_workspace (AC: 1)
# ---------------------------------------------------------------------------


def _inject_mock_document_manager(monkeypatch):
    """
    Inject a mock DocumentManager into sys.modules so the lazy import
    inside _init_workspace uses it instead of triggering the real import chain.
    Returns the mock DocumentManager class.
    """
    mock_dm_cls = MagicMock(name="DocumentManager")
    mock_module = ModuleType("lightrag.api.routers.document_routes")
    mock_module.DocumentManager = mock_dm_cls

    # Ensure the parent package is also in sys.modules to avoid Python
    # trying to load __init__.py (which triggers the auth import chain).
    if "lightrag.api.routers" not in sys.modules:
        parent_mock = ModuleType("lightrag.api.routers")
        monkeypatch.setitem(sys.modules, "lightrag.api.routers", parent_mock)

    monkeypatch.setitem(
        sys.modules, "lightrag.api.routers.document_routes", mock_module
    )
    return mock_dm_cls


class TestInitWorkspace:
    @pytest.mark.asyncio
    async def test_creates_rag_and_doc_manager_and_caches(self, tmp_path, monkeypatch):
        mock_dm_cls = _inject_mock_document_manager(monkeypatch)
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        mock_rag = _mock_rag()
        mock_dm_instance = MagicMock()
        mock_dm_cls.return_value = mock_dm_instance

        with patch("lightrag.api.workspace_manager.LightRAG", return_value=mock_rag):
            await mgr._init_workspace("alpha")

        assert mgr._instances["alpha"] is mock_rag
        assert mgr._doc_managers["alpha"] is mock_dm_instance
        mock_rag.initialize_storages.assert_awaited_once()
        mock_rag.check_and_migrate_data.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_default_workspace_uses_base_working_dir(self, tmp_path, monkeypatch):
        _inject_mock_document_manager(monkeypatch)
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        mock_rag = _mock_rag()

        captured_kwargs = {}

        def capture_rag(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_rag

        with patch("lightrag.api.workspace_manager.LightRAG", side_effect=capture_rag):
            await mgr._init_workspace("")

        assert captured_kwargs["working_dir"] == args.working_dir
        assert captured_kwargs["workspace"] == ""

    @pytest.mark.asyncio
    async def test_named_workspace_uses_subdirectory(self, tmp_path, monkeypatch):
        _inject_mock_document_manager(monkeypatch)
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        mock_rag = _mock_rag()

        captured_kwargs = {}

        def capture_rag(**kwargs):
            captured_kwargs.update(kwargs)
            return mock_rag

        with patch("lightrag.api.workspace_manager.LightRAG", side_effect=capture_rag):
            await mgr._init_workspace("alpha")

        expected_wd = str(Path(args.working_dir) / "alpha")
        assert captured_kwargs["working_dir"] == expected_wd
        assert captured_kwargs["workspace"] == "alpha"


# ---------------------------------------------------------------------------
# register_workspace (AC: 2, 7)
# ---------------------------------------------------------------------------


class TestRegisterWorkspace:
    @pytest.mark.asyncio
    async def test_invalid_name_raises_422(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        with pytest.raises(HTTPException) as exc_info:
            await mgr.register_workspace("my workspace")
        assert exc_info.value.status_code == 422

    @pytest.mark.asyncio
    async def test_reserved_name_default_raises_400(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        with pytest.raises(HTTPException) as exc_info:
            await mgr.register_workspace("default")
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_duplicate_name_raises_409(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha"])
        with pytest.raises(HTTPException) as exc_info:
            await mgr.register_workspace("alpha")
        assert exc_info.value.status_code == 409

    @pytest.mark.asyncio
    async def test_successful_registration(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args)

        with patch.object(mgr, "_init_workspace", new=AsyncMock()) as mock_init:
            await mgr.register_workspace("alpha")

        mock_init.assert_awaited_once_with("alpha")
        assert "alpha" in mgr._registry
        # registry persisted
        reg_path = tmp_path / REGISTRY_FILE
        assert json.loads(reg_path.read_text()) == ["alpha"]

    @pytest.mark.asyncio
    async def test_concurrent_registration_calls_init_once(self, tmp_path):
        """Two concurrent register_workspace("alpha") calls → _init_workspace called once,
        second caller gets 409."""
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        call_count = 0

        async def slow_init(name):
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0)

        with patch.object(mgr, "_init_workspace", new=slow_init):
            results = await asyncio.gather(
                mgr.register_workspace("alpha"),
                mgr.register_workspace("alpha"),
                return_exceptions=True,
            )

        # Exactly one should succeed, one should raise HTTPException 409
        exceptions = [r for r in results if isinstance(r, HTTPException)]
        successes = [r for r in results if r is None]
        assert len(successes) == 1
        assert len(exceptions) == 1
        assert exceptions[0].status_code == 409
        assert call_count == 1


# ---------------------------------------------------------------------------
# prewarm_all (AC: 3)
# ---------------------------------------------------------------------------


class TestPrewarmAll:
    @pytest.mark.asyncio
    async def test_prewarms_default_and_registered(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha", "beta"])
        initialized = []

        async def fake_init(ws):
            initialized.append(ws)

        with patch.object(mgr, "_init_workspace", new=fake_init):
            await mgr.prewarm_all()

        assert sorted(initialized) == sorted(["", "alpha", "beta"])

    @pytest.mark.asyncio
    async def test_prewarms_default_even_with_empty_registry(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=[])
        initialized = []

        async def fake_init(ws):
            initialized.append(ws)

        with patch.object(mgr, "_init_workspace", new=fake_init):
            await mgr.prewarm_all()

        assert initialized == [""]


# ---------------------------------------------------------------------------
# get_rag / get_doc_manager / default_rag (AC: 4, 5, 6, 7)
# ---------------------------------------------------------------------------


class TestRequestResolvers:
    def _make_request(self, header_value: str | None = None):
        mock_req = MagicMock()
        headers = {}
        if header_value is not None:
            headers["LIGHTRAG-WORKSPACE"] = header_value
        mock_req.headers.get = lambda key, default="": headers.get(key, default)
        return mock_req

    def test_get_rag_no_header_returns_default(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        mock_rag = MagicMock()
        mgr._instances[""] = mock_rag
        request = self._make_request(header_value=None)
        result = mgr.get_rag(request)
        assert result is mock_rag

    def test_get_rag_registered_workspace(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha"])
        mock_rag = MagicMock()
        mgr._instances["alpha"] = mock_rag
        request = self._make_request(header_value="alpha")
        result = mgr.get_rag(request)
        assert result is mock_rag

    def test_get_rag_unknown_workspace_raises_400(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=[])
        request = self._make_request(header_value="unknown")
        with pytest.raises(HTTPException) as exc_info:
            mgr.get_rag(request)
        assert exc_info.value.status_code == 400

    def test_get_rag_invalid_chars_raises_422(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        request = self._make_request(header_value="my workspace")
        with pytest.raises(HTTPException) as exc_info:
            mgr.get_rag(request)
        assert exc_info.value.status_code == 422

    def test_get_doc_manager_returns_correct_instance(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha"])
        mock_dm = MagicMock()
        mgr._doc_managers["alpha"] = mock_dm
        request = self._make_request(header_value="alpha")
        result = mgr.get_doc_manager(request)
        assert result is mock_dm

    def test_default_rag_property(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        mock_rag = MagicMock()
        mgr._instances[""] = mock_rag
        assert mgr.default_rag is mock_rag


# ---------------------------------------------------------------------------
# delete_workspace (AC: 8, 9, 10, 11)
# ---------------------------------------------------------------------------


class TestDeleteWorkspace:
    @pytest.mark.asyncio
    async def test_delete_empty_string_raises_400(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        with pytest.raises(HTTPException) as exc_info:
            await mgr.delete_workspace("")
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_delete_default_raises_400(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        with pytest.raises(HTTPException) as exc_info:
            await mgr.delete_workspace("default")
        assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_delete_nonexistent_raises_404(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=[])
        with pytest.raises(HTTPException) as exc_info:
            await mgr.delete_workspace("nonexistent")
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_delete_busy_pipeline_raises_409(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha"])
        mock_rag = _mock_rag()
        mgr._instances["alpha"] = mock_rag
        mgr._doc_managers["alpha"] = MagicMock()

        with patch(
            "lightrag.api.workspace_manager.get_namespace_data",
            new=AsyncMock(return_value={"busy": True}),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await mgr.delete_workspace("alpha")

        assert exc_info.value.status_code == 409
        assert "cancel_pipeline" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_delete_success_path(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha"])
        mock_rag = _mock_rag()
        mgr._instances["alpha"] = mock_rag
        mgr._doc_managers["alpha"] = MagicMock()
        mgr._locks["alpha"] = asyncio.Lock()

        with patch(
            "lightrag.api.workspace_manager.get_namespace_data",
            new=AsyncMock(return_value={"busy": False}),
        ):
            await mgr.delete_workspace("alpha")

        mock_rag.finalize_storages.assert_awaited_once()
        # all storages had drop() called
        for attr in [
            "full_docs", "text_chunks", "full_entities", "full_relations",
            "entity_chunks", "relation_chunks", "entities_vdb", "relationships_vdb",
            "chunks_vdb", "chunk_entity_relation_graph", "llm_response_cache", "doc_status",
        ]:
            getattr(mock_rag, attr).drop.assert_awaited_once()

        assert "alpha" not in mgr._instances
        assert "alpha" not in mgr._doc_managers
        assert "alpha" not in mgr._locks
        assert "alpha" not in mgr._registry
        # registry persisted
        reg_path = tmp_path / REGISTRY_FILE
        assert json.loads(reg_path.read_text()) == []

    @pytest.mark.asyncio
    async def test_delete_cleans_up_even_if_finalize_raises(self, tmp_path):
        """Cleanup (evict + registry remove) must run even when finalize_storages fails."""
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha"])
        mock_rag = _mock_rag()
        mock_rag.finalize_storages = AsyncMock(side_effect=RuntimeError("finalize failed"))
        mgr._instances["alpha"] = mock_rag
        mgr._doc_managers["alpha"] = MagicMock()
        mgr._locks["alpha"] = asyncio.Lock()

        with patch(
            "lightrag.api.workspace_manager.get_namespace_data",
            new=AsyncMock(return_value={"busy": False}),
        ):
            with pytest.raises(RuntimeError, match="finalize failed"):
                await mgr.delete_workspace("alpha")

        assert "alpha" not in mgr._instances
        assert "alpha" not in mgr._doc_managers
        assert "alpha" not in mgr._registry

    @pytest.mark.asyncio
    async def test_delete_drops_data_before_finalizing_storages(self, tmp_path):
        """drop() must run before finalize_storages(): finalize releases the
        backend clients (Mongo/PG/FalkorDB) that drop() needs, so the reverse
        order deletes the registry entry but leaves all data behind."""
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha"])
        mock_rag = _mock_rag()
        call_order = []
        for attr in [
            "full_docs", "text_chunks", "full_entities", "full_relations",
            "entity_chunks", "relation_chunks", "entities_vdb", "relationships_vdb",
            "chunks_vdb", "chunk_entity_relation_graph", "llm_response_cache", "doc_status",
        ]:
            getattr(mock_rag, attr).drop = AsyncMock(
                side_effect=lambda a=attr: call_order.append(f"drop:{a}")
            )
        mock_rag.finalize_storages = AsyncMock(
            side_effect=lambda: call_order.append("finalize")
        )
        mgr._instances["alpha"] = mock_rag
        mgr._doc_managers["alpha"] = MagicMock()

        with patch(
            "lightrag.api.workspace_manager.get_namespace_data",
            new=AsyncMock(return_value={"busy": False}),
        ), patch(
            "lightrag.api.workspace_manager.get_namespace_lock",
            new=MagicMock(return_value=asyncio.Lock()),
        ):
            await mgr.delete_workspace("alpha")

        assert call_order[-1] == "finalize"
        assert len(call_order) == 13  # 12 drops, then finalize
        assert "alpha" not in mgr._registry

    @pytest.mark.asyncio
    async def test_delete_drop_failure_keeps_workspace_for_retry(self, tmp_path):
        """A failed drop() must surface as a 500 and keep the workspace
        registered (error state) instead of silently leaving data behind."""
        args = _make_args(tmp_path)
        mgr = _make_manager(args, registry=["alpha"])
        mock_rag = _mock_rag()
        mock_rag.chunks_vdb.drop = AsyncMock(side_effect=RuntimeError("db gone"))
        # Backends may also report failure via a status dict instead of raising
        mock_rag.doc_status.drop = AsyncMock(
            return_value={"status": "error", "message": "boom"}
        )
        mgr._instances["alpha"] = mock_rag
        mgr._doc_managers["alpha"] = MagicMock()

        with patch(
            "lightrag.api.workspace_manager.get_namespace_data",
            new=AsyncMock(return_value={"busy": False}),
        ), patch(
            "lightrag.api.workspace_manager.get_namespace_lock",
            new=MagicMock(return_value=asyncio.Lock()),
        ):
            with pytest.raises(HTTPException) as exc_info:
                await mgr.delete_workspace("alpha")

        assert exc_info.value.status_code == 500
        assert "alpha" in mgr._registry
        assert "alpha" in mgr._error_workspaces
        # clients are still released even when a drop fails
        mock_rag.finalize_storages.assert_awaited_once()


# ---------------------------------------------------------------------------
# finalize_all (AC: 1)
# ---------------------------------------------------------------------------


class TestFinalizeAll:
    @pytest.mark.asyncio
    async def test_finalizes_all_instances(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        rags = {ws: _mock_rag() for ws in ["", "alpha", "beta"]}
        mgr._instances = rags

        await mgr.finalize_all()

        for rag in rags.values():
            rag.finalize_storages.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_finalize_continues_on_error(self, tmp_path):
        args = _make_args(tmp_path)
        mgr = _make_manager(args)
        rag_ok = _mock_rag()
        rag_bad = _mock_rag()
        rag_bad.finalize_storages = AsyncMock(side_effect=RuntimeError("boom"))
        mgr._instances = {"": rag_bad, "alpha": rag_ok}

        await mgr.finalize_all()  # must not raise

        rag_ok.finalize_storages.assert_awaited_once()
