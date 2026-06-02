"""OpenSearch 비동기 클라이언트 생성과 연결 오류의 503 매핑."""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from opensearchpy import AsyncOpenSearch
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError


logger = logging.getLogger(__name__)

SEARCH_UNAVAILABLE_DETAIL = "검색 서비스를 일시적으로 사용할 수 없습니다"


def create_opensearch_client(url: str) -> AsyncOpenSearch:
    return AsyncOpenSearch(hosts=[url])


async def _handle_connection_error(_: Request, exc: Exception) -> JSONResponse:
    logger.error("OpenSearch 연결 실패", exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": SEARCH_UNAVAILABLE_DETAIL},
    )


def register_opensearch_error_handler(app: FastAPI) -> None:
    """service 계층에서 try/except를 반복하지 않도록 연결 오류를 전역에서 503으로 매핑한다."""
    app.add_exception_handler(OpenSearchConnectionError, _handle_connection_error)
