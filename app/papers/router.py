import uuid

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
    PaperUpdate,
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
    paper_id: uuid.UUID,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> PaperResponse:
    return await service.get_paper(opensearch, settings.papers_index, str(paper_id))


@router.put("/{paper_id}")
async def update_paper(
    paper_id: uuid.UUID,
    payload: PaperUpdate,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> PaperResponse:
    return await service.update_paper(opensearch, embeddings, settings.papers_index, str(paper_id), payload)


@router.delete("/{paper_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_paper(
    paper_id: uuid.UUID,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> None:
    await service.delete_paper(opensearch, settings.papers_index, str(paper_id))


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
    """발명 내용과 의미가 유사한 논문을 벡터 검색한다.

    주의: 이 응답의 `total`은 kNN 상위 k개(limit) 기준이다. 조건에 맞는 전체 논문
    개수가 필요하면 검색식 검색(`/papers/search/expression`) 또는 `/papers/count`를 사용할 것.
    """
    return await service.search_semantic(opensearch, embeddings, settings.papers_index, payload.query, payload.limit)


@router.post("/search/hybrid")
async def search_hybrid(
    payload: HybridSearchRequest,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> SearchResponse:
    return await service.search_hybrid(
        opensearch,
        embeddings,
        settings.papers_index,
        payload.query,
        payload.limit,
        expression=payload.expression,
    )


@router.post("/count")
async def count_papers(
    payload: CountRequest,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> CountResponse:
    total = await service.count_papers(opensearch, settings.papers_index, payload.expression)
    return CountResponse(total=total)
