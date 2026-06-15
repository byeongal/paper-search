from fastapi import APIRouter, status

from app.papers import service
from app.papers.dependencies import EmbeddingsDep, OpenSearchDep, SettingsDep
from app.papers.schemas import (
    PaperCreate,
    PaperResponse,
    PaperUpdate,
    SearchRequest,
    SearchResponse,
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


@router.put("/{paper_id}")
async def update_paper(
    paper_id: str,
    payload: PaperUpdate,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> PaperResponse:
    return await service.update_paper(opensearch, embeddings, settings.papers_index, paper_id, payload)


@router.delete("/{paper_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_paper(
    paper_id: str,
    opensearch: OpenSearchDep,
    settings: SettingsDep,
) -> None:
    await service.delete_paper(opensearch, settings.papers_index, paper_id)


@router.post("/search")
async def search_papers(
    payload: SearchRequest,
    opensearch: OpenSearchDep,
    embeddings: EmbeddingsDep,
    settings: SettingsDep,
) -> SearchResponse:
    """필드(제목/초록/제목+초록)·랭킹 방식(BM25/벡터/하이브리드)·가중치로 논문을 검색한다.

    주의: 벡터/하이브리드 검색의 `total`은 kNN 상위 k개(limit) 기준이다. BM25 검색은
    조건에 맞는 정확한 전체 개수를 반환한다.
    """
    return await service.search(opensearch, embeddings, settings.papers_index, payload)
