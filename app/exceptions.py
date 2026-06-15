import logging
from typing import cast

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse


logger = logging.getLogger(__name__)

INTERNAL_ERROR_DETAIL = "내부 서버 오류가 발생했습니다"


class DetailedException(Exception):
    """도메인 예외의 베이스.

    각 도메인은 `app/<domain>/exceptions.py` 에서 아래 베이스를 상속한다. service
    안에서는 맨 `HTTPException` 대신 이 예외를 던지면 일관된 JSON 응답으로 매핑된다.
    """

    status_code: int = 500
    detail: str = "Internal server error"

    def __init__(self, detail: str | None = None) -> None:
        if detail is not None:
            self.detail = detail
        super().__init__(self.detail)


class NotFound(DetailedException):
    status_code = 404
    detail = "Not found"


class BadRequest(DetailedException):
    status_code = 400
    detail = "Bad request"


class PermissionDenied(DetailedException):
    status_code = 403
    detail = "Permission denied"


async def _handle_detailed_exception(_: Request, exc: Exception) -> JSONResponse:
    detailed = cast(DetailedException, exc)
    return JSONResponse(status_code=detailed.status_code, content={"detail": detailed.detail})


async def _handle_unexpected_exception(_: Request, exc: Exception) -> JSONResponse:
    """처리되지 않은 모든 예외를 일관된 JSON 500으로 매핑한다(plain text 'Internal Server Error' 방지)."""
    logger.error("처리되지 않은 예외", exc_info=exc)
    return JSONResponse(status_code=500, content={"detail": INTERNAL_ERROR_DETAIL})


def register_exception_handlers(app: FastAPI) -> None:
    """도메인 예외와 미처리 예외를 일관된 JSON 응답으로 매핑하는 핸들러를 등록한다."""
    app.add_exception_handler(DetailedException, _handle_detailed_exception)
    app.add_exception_handler(Exception, _handle_unexpected_exception)
