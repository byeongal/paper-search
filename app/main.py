from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from app.config import get_settings
from app.embeddings import EmbeddingClient
from app.exceptions import register_exception_handlers
from app.health import router as health_router
from app.opensearch import create_opensearch_client, register_opensearch_error_handler
from app.papers import router as papers_router
from app.papers.index import ensure_search_resources


EMBEDDING_TIMEOUT_SECONDS = 30.0


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """기동 시 클라이언트를 만들고 인덱스/파이프라인을 보장하며, 종료 시 정리한다."""
    settings = get_settings()
    opensearch = create_opensearch_client(settings.opensearch_url)
    http_client = httpx.AsyncClient(base_url=settings.embedding_base_url, timeout=EMBEDDING_TIMEOUT_SECONDS)
    try:
        app.state.opensearch = opensearch
        app.state.embeddings = EmbeddingClient(
            http_client=http_client,
            model=settings.embedding_model,
            query_prompt=settings.query_prompt,
            doc_prompt=settings.doc_prompt,
        )
        await ensure_search_resources(opensearch, settings.papers_index, settings.embedding_dimension)
        yield
    finally:
        await opensearch.close()
        await http_client.aclose()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan)

    register_exception_handlers(app)
    register_opensearch_error_handler(app)
    app.include_router(health_router.router)
    app.include_router(papers_router.router)

    return app


app = create_app()
