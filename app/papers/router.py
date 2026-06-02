from fastapi import APIRouter, status

from app.papers import service
from app.papers.dependencies import EmbeddingsDep, OpenSearchDep, SettingsDep
from app.papers.schemas import PaperCreate, PaperResponse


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
