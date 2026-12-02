import hmac
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from app.services.run_service import RunService


def get_run_service(request: Request) -> RunService:
    service: RunService = request.app.state.run_service
    return service


def get_owner_id(request: Request, x_api_key: Annotated[str | None, Header()] = None) -> str:
    """P0 auth: X-API-Key mapped to an owner id (constant-time comparison)."""
    owners: dict[str, str] = request.app.state.api_key_owners
    if x_api_key:
        for key, owner in owners.items():
            if hmac.compare_digest(key.encode(), x_api_key.encode()):
                return owner
    raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid API key")


OwnerId = Annotated[str, Depends(get_owner_id)]
Service = Annotated[RunService, Depends(get_run_service)]
