from pydantic import BaseModel


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    """Uniform API error body. Never carries stack traces or secrets."""

    error: ErrorDetail
    request_id: str
