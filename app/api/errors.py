"""Uniform error responses and request ids. Internal details never reach the client."""

import logging
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import Response

from app.schemas.errors import ErrorDetail, ErrorResponse
from app.services.run_service import IdempotencyConflict, NotFound, ReportNotReady

log = logging.getLogger(__name__)


def request_id(request: Request) -> str:
    return getattr(request.state, "request_id", "unknown")


def error_response(request: Request, status_code: int, code: str, message: str) -> JSONResponse:
    body = ErrorResponse(
        error=ErrorDetail(code=code, message=message), request_id=request_id(request)
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(),
        headers={"X-Request-ID": request_id(request)},
    )


def install(app: FastAPI) -> None:
    @app.middleware("http")
    async def add_request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request.state.request_id = uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def on_validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        parts = []
        for err in exc.errors()[:5]:
            loc = ".".join(str(p) for p in err.get("loc", ()) if p != "body")
            parts.append(f"{loc}: {err.get('msg')}")
        return error_response(request, 422, "validation_error", "; ".join(parts))

    @app.exception_handler(NotFound)
    async def on_not_found(request: Request, exc: NotFound) -> JSONResponse:
        # Same answer for "does not exist" and "belongs to someone else" (SEC-03).
        return error_response(request, status.HTTP_404_NOT_FOUND, "not_found", exc.message)

    @app.exception_handler(ReportNotReady)
    async def on_report_not_ready(request: Request, exc: ReportNotReady) -> JSONResponse:
        return error_response(request, status.HTTP_409_CONFLICT, "report_not_ready", exc.message)

    @app.exception_handler(IdempotencyConflict)
    async def on_idem(request: Request, exc: IdempotencyConflict) -> JSONResponse:
        return error_response(
            request,
            status.HTTP_409_CONFLICT,
            "idempotency_conflict",
            "Idempotency-Key was already used with a different request body",
        )

    @app.exception_handler(StarletteHTTPException)
    async def on_http(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {
            401: "unauthorized",
            404: "not_found",
            405: "method_not_allowed",
            429: "rate_limited",
        }.get(exc.status_code, "http_error")
        return error_response(request, exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def on_unhandled(request: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error", extra={"request_id": request_id(request)})
        return error_response(request, 500, "internal_error", "internal error")
