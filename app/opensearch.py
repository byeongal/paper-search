"""OpenSearch 비동기 클라이언트 생성과 연결 오류의 503 매핑."""

import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from opensearchpy import AsyncOpenSearch
from opensearchpy.exceptions import ConnectionError as OpenSearchConnectionError
from opensearchpy.exceptions import OpenSearchException


logger = logging.getLogger(__name__)

SEARCH_UNAVAILABLE_DETAIL = "검색 서비스를 일시적으로 사용할 수 없습니다"
SEARCH_FAILED_DETAIL = "검색 엔진이 요청을 처리하지 못했습니다"


def create_opensearch_client(url: str) -> AsyncOpenSearch:
    return AsyncOpenSearch(hosts=[url])


async def _handle_connection_error(_: Request, exc: Exception) -> JSONResponse:
    logger.error("OpenSearch 연결 실패", exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"detail": SEARCH_UNAVAILABLE_DETAIL},
    )


async def _handle_opensearch_error(_: Request, exc: Exception) -> JSONResponse:
    """연결 외의 OpenSearch 오류(잘못된 쿼리/매핑 등)를 502로 매핑한다.

    원인(쿼리·매핑 오류 등)은 응답에 노출하지 않고 서버 로그에만 상세히 남긴다.
    """
    logger.error("OpenSearch 요청 실패", exc_info=exc)
    return JSONResponse(
        status_code=status.HTTP_502_BAD_GATEWAY,
        content={"detail": SEARCH_FAILED_DETAIL},
    )


def register_opensearch_error_handler(app: FastAPI) -> None:
    """service 계층에서 try/except를 반복하지 않도록 OpenSearch 오류를 전역에서 매핑한다.

    연결 오류는 503, 그 외 OpenSearch 오류는 502로 매핑한다(가장 구체적인 핸들러 우선).
    """
    app.add_exception_handler(OpenSearchConnectionError, _handle_connection_error)
    app.add_exception_handler(OpenSearchException, _handle_opensearch_error)
