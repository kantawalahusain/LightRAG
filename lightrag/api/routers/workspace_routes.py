"""
Workspace lifecycle routes for the LightRAG API.
"""

from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from lightrag.api.workspace_manager import WorkspaceManager


class WorkspaceInitRequest(BaseModel):
    name: str


class WorkspaceInitResponse(BaseModel):
    status: str
    name: str


class WorkspaceDeleteResponse(BaseModel):
    status: str
    name: str


class WorkspaceReinitResponse(BaseModel):
    status: str
    name: str


def create_workspace_routes(
    workspace_manager: WorkspaceManager,
    api_key: Optional[str] = None,
):
    # Fresh router per call — a module-level instance would accumulate duplicate
    # routes when the factory is invoked more than once in the same process.
    from lightrag.api.utils_api import get_combined_auth_dependency  # lazy — avoids auth chain at import time

    router = APIRouter(tags=["workspaces"])
    combined_auth = get_combined_auth_dependency(api_key)

    @router.post(
        "/workspaces/init",
        status_code=201,
        dependencies=[Depends(combined_auth)],
        response_model=WorkspaceInitResponse,
    )
    async def init_workspace(body: WorkspaceInitRequest) -> WorkspaceInitResponse:
        await workspace_manager.register_workspace(body.name)
        return WorkspaceInitResponse(status="created", name=body.name)

    @router.get(
        "/workspaces",
        dependencies=[Depends(combined_auth)],
        response_model=list[str],
    )
    async def list_workspaces() -> list[str]:
        return ["default"] + workspace_manager.list_workspaces()

    @router.delete(
        "/workspaces/{name}",
        dependencies=[Depends(combined_auth)],
        response_model=WorkspaceDeleteResponse,
    )
    async def delete_workspace(name: str) -> WorkspaceDeleteResponse:
        await workspace_manager.delete_workspace(name)
        return WorkspaceDeleteResponse(status="deleted", name=name)

    @router.post(
        "/workspaces/{name}/reinit",
        status_code=200,
        dependencies=[Depends(combined_auth)],
        response_model=WorkspaceReinitResponse,
    )
    async def reinit_workspace(name: str) -> WorkspaceReinitResponse:
        """Re-initialize a workspace that failed during prewarm or had a teardown error."""
        await workspace_manager.reinit_workspace(name)
        return WorkspaceReinitResponse(status="reinitialized", name=name)

    return router
