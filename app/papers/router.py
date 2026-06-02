from fastapi import APIRouter, status

from app.papers import service
from app.papers.dependencies import EmbeddingsDep, OpenSearchDep, SettingsDep
from app.papers.schemas import (
    CountRequest,
    CountResponse,
    ExpressionSearchRequest,
    HybridSearchRequest,
    PaperCreate,
    PaperResponse,
    SearchResponse,
    SemanticSearchRequest,
)


router = APIRouter(prefix="/papers", tags=["papers"])


@router.post("", status_code=status.HTTP_201_CREATED)
async def add_paper(
    payload: PaperCreate,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> PaperResponse:
    return await service.add_paper(opensearch, embeddings, settings.papers_index, payload)


@router.get("/{paper_id}")
async def get_paper(
    paper_id: str,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> PaperResponse:
    return await service.get_paper(opensearch, settings.papers_index, paper_id)


@router.post("/search/expression")
async def search_expression(
    payload: ExpressionSearchRequest,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> SearchResponse:
    return await service.search_expression(opensearch, settings.papers_index, payload.expression, payload.limit)


@router.post("/search/semantic")
async def search_semantic(
    payload: SemanticSearchRequest,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> SearchResponse:
    return await service.search_semantic(opensearch, embeddings, settings.papers_index, payload.query, payload.limit)


@router.post("/search/hybrid")
async def search_hybrid(
    payload: HybridSearchRequest,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> SearchResponse:
    return await service.search_hybrid(opensearch, embeddings, settings.papers_index, payload.query, payload.limit)


@router.post("/count")
async def count_papers(
    payload: CountRequest,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> CountResponse:
    total = await service.count_papers(opensearch, settings.papers_index, payload.expression)
    return CountResponse(total=total)
