from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

from fastapi import HTTPException, Request

from lightrag import LightRAG
from lightrag.kg.shared_storage import get_namespace_data, get_namespace_lock
from lightrag.utils import logger

if TYPE_CHECKING:
    from lightrag.api.routers.document_routes import DocumentManager

WORKSPACE_NAME_RE = re.compile(r"^[a-zA-Z0-9_]+$")
REGISTRY_FILE = "workspaces.json"


class WorkspaceManager:
    """Manages LightRAG + DocumentManager instance pairs per workspace.

    Accepts a pre-built ``rag_kwargs`` dict (all LightRAG constructor params
    except ``working_dir`` and ``workspace``) so that workspace instances are
    configured identically to the default one created in ``create_app()``.
    """

    def __init__(
        self,
        args,
        rag_kwargs: dict,
        post_init_fn: Optional[Callable[[LightRAG], None]] = None,
    ) -> None:
        self._args = args
        self._rag_kwargs = rag_kwargs
        self._post_init_fn = post_init_fn
        self._instances: dict[str, LightRAG] = {}
        self._doc_managers: dict[str, DocumentManager] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._registry: list[str] = self._load_registry()
        # P9: serialises register/delete so setdefault+check+init are atomic
        self._registry_lock: asyncio.Lock = asyncio.Lock()
        # P4: workspaces currently being torn down; new requests get 503
        self._draining: set[str] = set()
        # P11: workspaces whose teardown failed; kept in registry so operators can retry DELETE
        self._error_workspaces: set[str] = set()

    # ------------------------------------------------------------------
    # Registry I/O
    # ------------------------------------------------------------------

    def _load_registry(self) -> list[str]:
        registry_path = Path(self._args.working_dir) / REGISTRY_FILE
        if not registry_path.exists():
            return []
        try:
            with open(registry_path) as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception as e:
            logger.warning(f"Failed to load workspace registry: {e}")
            return []

    def _save_registry_sync(self) -> None:
        # P2: write to tmp first; only replace the real file after a successful write
        registry_path = Path(self._args.working_dir) / REGISTRY_FILE
        tmp_path = registry_path.with_suffix(".json.tmp")
        try:
            with open(tmp_path, "w") as f:
                json.dump(self._registry, f)
            os.replace(tmp_path, registry_path)
        except Exception:
            # P2 / Windows: clean up the tmp file so stale partials don't accumulate
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except OSError:
                pass
            raise

    async def _save_registry(self) -> None:
        # P12: offload blocking file I/O off the event loop
        await asyncio.to_thread(self._save_registry_sync)

    def list_workspaces(self) -> list[str]:
        return list(self._registry)

    # ------------------------------------------------------------------
    # Workspace initialisation and prewarm
    # ------------------------------------------------------------------

    def _build_instance(self, workspace: str) -> None:
        """Synchronously construct LightRAG + DocumentManager for a workspace.

        Storage initialization is deferred — call _init_workspace to complete
        async setup before serving requests for this workspace.
        """
        from lightrag.api.routers.document_routes import DocumentManager

        args = self._args
        # P7: for the default slot, honour args.workspace so existing deployments
        # that ran with --workspace myproject keep their storage namespace on upgrade.
        effective_workspace = workspace if workspace else (getattr(args, "workspace", "") or "")
        rag = LightRAG(
            working_dir=str(Path(args.working_dir) / workspace) if workspace else args.working_dir,
            workspace=effective_workspace,
            **self._rag_kwargs,
        )
        self._instances[workspace] = rag
        self._doc_managers[workspace] = DocumentManager(args.input_dir, workspace=effective_workspace)

    async def _init_workspace(self, workspace: str) -> None:
        if workspace not in self._instances:
            self._build_instance(workspace)
        rag = self._instances[workspace]
        await rag.initialize_storages()
        await rag.check_and_migrate_data()
        if self._post_init_fn is not None:
            self._post_init_fn(rag)
        if not workspace:
            # P7: keep shared_storage's default namespace pointer in sync with rag.workspace
            from lightrag.kg.shared_storage import set_default_workspace
            set_default_workspace(rag.workspace)

    async def register_workspace(self, name: str) -> None:
        if not WORKSPACE_NAME_RE.match(name):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid workspace name '{name}'. Only alphanumeric and underscore allowed.",
            )
        if name in ("", "default"):
            raise HTTPException(
                status_code=400,
                detail=f"Workspace name '{name}' is reserved.",
            )

        # P9: _registry_lock serialises the full check+setdefault+init sequence
        async with self._registry_lock:
            if name in self._registry and name in self._instances:
                raise HTTPException(
                    status_code=409,
                    detail=f"Workspace '{name}' already registered.",
                )
            # Falls through when registered-but-not-initialized (failed prewarm):
            # treat as a re-init rather than a conflict.
            self._locks.setdefault(name, asyncio.Lock())
            async with self._locks[name]:
                await self._init_workspace(name)
                if name not in self._registry:
                    # P2: append in-memory only after the disk write succeeds
                    self._registry.append(name)
                    try:
                        await self._save_registry()
                    except Exception as e:
                        self._registry.remove(name)
                        raise HTTPException(
                            status_code=500,
                            detail=f"Workspace initialized but registry persist failed: {e}",
                        )
                self._error_workspaces.discard(name)

    async def prewarm_all(self) -> None:
        # P1: return_exceptions=True — one broken workspace must not block the others
        workspaces = [""] + list(self._registry)
        results = await asyncio.gather(
            *[self._init_workspace(ws) for ws in workspaces],
            return_exceptions=True,
        )
        for ws, result in zip(workspaces, results):
            if isinstance(result, Exception):
                if ws == "":
                    # Default workspace failing is fatal — server cannot serve any request.
                    raise RuntimeError(
                        f"Default workspace failed to initialize: {result}"
                    ) from result
                logger.error(
                    f"Workspace '{ws}' failed to initialize during prewarm: {result}. "
                    "It remains registered — POST /workspaces/init or POST /workspaces/{ws}/reinit to retry."
                )

    async def reinit_workspace(self, name: str) -> None:
        """Re-initialize a workspace that failed during prewarm or had a teardown error."""
        if name not in self._registry:
            raise HTTPException(status_code=404, detail=f"Workspace '{name}' not found.")
        async with self._registry_lock:
            self._locks.setdefault(name, asyncio.Lock())
            async with self._locks[name]:
                await self._init_workspace(name)
                self._error_workspaces.discard(name)

    # ------------------------------------------------------------------
    # Request resolvers
    # ------------------------------------------------------------------

    def _resolve_workspace(self, request: Optional[Request]) -> str:
        if request is None:
            return ""
        raw = request.headers.get("LIGHTRAG-WORKSPACE", "").strip()
        if not raw or raw == "default":
            return ""
        if not WORKSPACE_NAME_RE.match(raw):
            raise HTTPException(
                status_code=422,
                detail=f"Invalid workspace name '{raw}'. Only alphanumeric and underscore allowed.",
            )
        # P4: reject new requests to a workspace that is currently being torn down
        if raw in self._draining:
            raise HTTPException(
                status_code=503,
                detail=f"Workspace '{raw}' is being deleted.",
            )
        # P11: surface teardown-error state so clients know to retry or reinit
        if raw in self._error_workspaces:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Workspace '{raw}' is in error state. "
                    f"Retry DELETE /workspaces/{raw} or POST /workspaces/{raw}/reinit."
                ),
            )
        if raw not in self._registry:
            raise HTTPException(
                status_code=404,
                detail=f"Workspace '{raw}' not found. Register it via POST /workspaces/init.",
            )
        return raw

    def get_rag(
        self,
        request: Optional[Request] = None,
        workspace: Optional[str] = None,
    ) -> LightRAG:
        ws = workspace if workspace is not None else self._resolve_workspace(request)
        if ws not in self._instances:
            raise HTTPException(
                status_code=503,
                detail=f"Workspace '{ws or 'default'}' is registered but not yet initialized. Server may still be warming up.",
            )
        return self._instances[ws]

    def get_doc_manager(
        self,
        request: Optional[Request] = None,
        workspace: Optional[str] = None,
    ) -> DocumentManager:
        ws = workspace if workspace is not None else self._resolve_workspace(request)
        if ws not in self._doc_managers:
            raise HTTPException(
                status_code=503,
                detail=f"Workspace '{ws or 'default'}' is registered but not yet initialized. Server may still be warming up.",
            )
        return self._doc_managers[ws]

    @property
    def default_rag(self) -> LightRAG:
        # P3: guard against KeyError if prewarm failed for the default workspace
        rag = self._instances.get("")
        if rag is None:
            raise HTTPException(
                status_code=503,
                detail="Default workspace is not initialized.",
            )
        return rag

    # ------------------------------------------------------------------
    # Workspace deletion
    # ------------------------------------------------------------------

    async def delete_workspace(self, name: str) -> None:
        if name in ("", "default"):
            raise HTTPException(
                status_code=400,
                detail="Cannot delete the default workspace.",
            )
        if name not in self._registry:
            raise HTTPException(
                status_code=404,
                detail=f"Workspace '{name}' not found.",
            )

        # P4: signal _resolve_workspace to reject new requests for this workspace
        self._draining.add(name)
        try:
            self._locks.setdefault(name, asyncio.Lock())
            async with self._locks[name]:
                if name not in self._registry:
                    raise HTTPException(
                        status_code=404,
                        detail=f"Workspace '{name}' not found.",
                    )

                # P6: check pipeline busy under the namespace lock and atomically set
                # destructive_busy so no new pipeline work can start during teardown.
                from lightrag.exceptions import PipelineNotInitializedError
                try:
                    pipeline_status = await get_namespace_data(
                        "pipeline_status", workspace=name
                    )
                    pipeline_status_lock = get_namespace_lock(
                        "pipeline_status", workspace=name
                    )
                    async with pipeline_status_lock:
                        if pipeline_status.get("busy", False):
                            raise HTTPException(
                                status_code=409,
                                detail="Pipeline is active. Call POST /documents/cancel_pipeline first.",
                            )
                        pipeline_status["destructive_busy"] = True
                except PipelineNotInitializedError:
                    pass  # no pipeline was ever started; proceed

                # Handle retry for an errored workspace (instances may already be removed)
                rag = self._instances.get(name)
                teardown_ok = True

                if rag is not None:
                    # Drop data BEFORE finalizing: finalize_storages() releases the
                    # backend clients (Mongo/PG/FalkorDB) that drop() needs, so the
                    # reverse order silently left all workspace data behind.
                    teardown_ok = await self._drop_all_storages(rag)
                    try:
                        await rag.finalize_storages()
                    except Exception as e:
                        teardown_ok = False
                        logger.warning(f"finalize_storages() failed for workspace '{name}': {e}")

                if not teardown_ok:
                    # P11: remove from live serving but keep in registry so operators can retry.
                    self._instances.pop(name, None)
                    self._doc_managers.pop(name, None)
                    self._error_workspaces.add(name)
                    raise HTTPException(
                        status_code=500,
                        detail=(
                            f"Workspace '{name}' storage teardown failed; its data may "
                            f"not have been fully removed. It remains registered. "
                            f"POST /workspaces/{name}/reinit, then retry DELETE "
                            f"/workspaces/{name}."
                        ),
                    )

                # P2: remove from in-memory only after the disk write succeeds
                self._registry.remove(name)
                try:
                    await self._save_registry()
                except Exception as e:
                    self._registry.append(name)
                    raise HTTPException(
                        status_code=500,
                        detail=f"Storage torn down but registry persist failed: {e}",
                    )
                self._instances.pop(name, None)
                self._doc_managers.pop(name, None)
                self._error_workspaces.discard(name)

        finally:
            # P4: always unblock new requests regardless of outcome
            self._draining.discard(name)

        # P10: delete the lock AFTER the async-with has released it, not inside it,
        # to avoid a use-after-delete resurrection race.
        self._locks.pop(name, None)

    async def _drop_all_storages(self, rag: LightRAG) -> bool:
        """Drop persisted data for every storage of a workspace.

        Must run BEFORE finalize_storages(): finalize releases the backend
        clients that drop() needs. Returns True only if every drop succeeded;
        backends report failure either by raising or by returning
        {"status": "error", ...}.
        """
        all_ok = True
        for storage in [
            rag.full_docs,
            rag.text_chunks,
            rag.full_entities,
            rag.full_relations,
            rag.entity_chunks,
            rag.relation_chunks,
            rag.entities_vdb,
            rag.relationships_vdb,
            rag.chunks_vdb,
            rag.chunk_entity_relation_graph,
            rag.llm_response_cache,
            rag.doc_status,
        ]:
            if storage:
                try:
                    result = await storage.drop()
                except Exception as e:
                    all_ok = False
                    logger.warning(f"drop() failed for {storage}: {e}")
                    continue
                if isinstance(result, dict) and result.get("status") == "error":
                    all_ok = False
                    logger.warning(
                        f"drop() failed for {storage}: {result.get('message')}"
                    )
        return all_ok

    # ------------------------------------------------------------------
    # Lifespan shutdown
    # ------------------------------------------------------------------

    async def finalize_all(self) -> None:
        # P5: snapshot the dict so a concurrent delete_workspace can't cause
        # "dictionary changed size during iteration" mid-loop
        for ws, rag in list(self._instances.items()):
            try:
                await rag.finalize_storages()
            except Exception as e:
                logger.warning(f"finalize_storages() failed for workspace '{ws}': {e}")
